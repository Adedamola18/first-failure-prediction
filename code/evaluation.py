"""Phase 4: metrics, confidence intervals, significance tests and plots.

Primary metric: average precision (the area under the precision-recall curve), read against the
prevalence, which is what random guessing scores. Also: precision at an alert budget (the top 1%
and 5% of runs by score), and precision, recall and F1 at a chosen threshold.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, precision_recall_curve

from config import SEED

BUDGETS = (0.01, 0.05)


def average_precision(y, s):
    return float(average_precision_score(y, s))


def precision_at_budget(y, s, frac):
    """Share of real onsets among the top `frac` of runs by score (ties keep their original order)."""
    y, s = np.asarray(y), np.asarray(s)
    k = max(1, int(round(frac * len(s))))
    top = np.argsort(-s, kind='mergesort')[:k]
    return float(y[top].mean())


def threshold_max_f1(y, s):
    """Score threshold with the highest F1 (on validation data). Ties go to the higher threshold."""
    p, r, t = precision_recall_curve(y, s)
    f1 = np.where(p[:-1] + r[:-1] > 0, 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12), 0.0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(t[best])


def threshold_for_budget(s, frac):
    """Score threshold that flags about the top `frac` of runs (on validation data)."""
    return float(np.quantile(np.asarray(s), 1 - frac))


def at_threshold(y, s, thr):
    """Precision, recall and F1 when runs with score >= thr are flagged."""
    y, flag = np.asarray(y).astype(bool), np.asarray(s) >= thr
    tp = int((flag & y).sum())
    precision = tp / flag.sum() if flag.sum() else 0.0
    recall = tp / y.sum() if y.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'precision': float(precision), 'recall': float(recall), 'f1': float(f1), 'flagged': int(flag.sum())}


def brier(y, p):
    """Mean squared gap between the predicted probability and the outcome."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def expected_calibration_error(y, p, bins=10):
    """Run-weighted mean gap between predicted and observed onset rates, in equal-count bins of the score."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    parts = np.array_split(np.argsort(p, kind='mergesort'), bins)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in parts) / len(y))


def fit_platt(y, s):
    """Platt scaling: a one-feature logistic regression on logit(score), fitted on validation scores.

    Returns a function that maps scores to calibrated probabilities. The map rises with the score,
    so ranking metrics (average precision, precision at a budget) do not change.
    """
    from sklearn.linear_model import LogisticRegression
    logit = lambda s: np.log(np.clip(s, 1e-9, 1 - 1e-9) / (1 - np.clip(s, 1e-9, 1 - 1e-9)))[:, None]
    m = LogisticRegression(C=1e6).fit(logit(np.asarray(s, float)), np.asarray(y))
    return lambda s: m.predict_proba(logit(np.asarray(s, float)))[:, 1]


def bootstrap_ci(y, s, metric, n_boot=1000, seed=SEED, groups=None, level=0.95):
    """Percentile bootstrap interval for metric(y, s).

    With `groups` (for example repositories), whole groups are resampled, which respects the
    correlation between runs of the same project. Resamples without any onset are skipped.
    """
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    if groups is None:
        draws = (rng.integers(0, len(y), len(y)) for _ in range(n_boot))
    else:
        groups = np.asarray(groups)
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        draws = (np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(n_boot))
    vals = [metric(y[i], s[i]) for i in draws if y[i].any()]
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def per_repo_ap(y, s, repo, min_onsets=1):
    """Average precision inside each repository that has at least `min_onsets` onsets."""
    d = pd.DataFrame({'y': np.asarray(y), 's': np.asarray(s), 'repo': np.asarray(repo)})
    out = {r: average_precision(g['y'], g['s']) for r, g in d.groupby('repo') if g['y'].sum() >= min_onsets}
    return pd.Series(out, name='ap').sort_index()


def paired_wilcoxon(model, baseline):
    """One-sided Wilcoxon signed-rank test that the model beats the baseline across repositories.

    `model` and `baseline` are per-repository scores (pandas Series); only shared repositories count.
    """
    both = pd.concat([model.rename('m'), baseline.rename('b')], axis=1).dropna()
    diff = both['m'] - both['b']
    if (diff == 0).all():
        return {'repos': len(both), 'median_gain': 0.0, 'wins': 0, 'p': 1.0}
    res = wilcoxon(both['m'], both['b'], alternative='greater')
    return {'repos': int(len(both)), 'median_gain': float(diff.median()), 'wins': int((diff > 0).sum()), 'p': float(res.pvalue)}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the original order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def evaluate(y, s, groups=None, thr=None, n_boot=1000, seed=SEED):
    """All Deliverable 2 metrics for one model on one test set, with 95% bootstrap intervals."""
    y, s = np.asarray(y), np.asarray(s)
    prevalence = float(y.mean())
    ap = average_precision(y, s)
    out = {'n': int(len(y)), 'onsets': int(y.sum()), 'prevalence': prevalence,
           'ap': ap, 'ap_ci': bootstrap_ci(y, s, average_precision, n_boot, seed, groups),
           'ap_over_prevalence': ap / prevalence if prevalence else float('nan')}
    for b in BUDGETS:
        f = lambda yy, ss, b=b: precision_at_budget(yy, ss, b)
        out[f'precision_top{int(b * 100)}'] = f(y, s)
        out[f'precision_top{int(b * 100)}_ci'] = bootstrap_ci(y, s, f, n_boot, seed, groups)
    if thr is not None:
        out['at_threshold'] = {'threshold': float(thr), **at_threshold(y, s, thr)}
    return out


# ---------------------------------------------------------------- plots
INK, COBALT, BLAZE, GREY = '#111111', '#1F6BFF', '#FF5A1F', '#9A9A9A'
COLORS = [COBALT, BLAZE, '#00A888', '#D28E05', '#6A4CE2', '#E24D8B']


def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, color='#E6E6E6', linewidth=0.6)
    ax.set_axisbelow(True)


def plot_pr_curves(curves, path, title='Precision-recall on the test set'):
    """curves: {name: (y, s)}. Draws each curve and the prevalence floor (random guessing)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    prevalence = None
    for (name, (y, s)), c in zip(curves.items(), COLORS):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=c, linewidth=2, label=f'{name} (AP {average_precision(y, s):.3f})')
        prevalence = float(np.mean(y))
    ax.axhline(prevalence, color=GREY, linestyle='--', linewidth=1.2, label=f'random guessing ({prevalence:.3f})')
    ax.set_xlabel('Recall'), ax.set_ylabel('Precision'), ax.set_title(title, loc='left')
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_calibration(y, s, path, bins=10, title='Calibration on the test set'):
    """Mean predicted probability against the observed onset rate, in equal-count bins."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = pd.DataFrame({'y': y, 's': s}).sort_values('s')
    d['bin'] = pd.qcut(d['s'].rank(method='first'), bins, labels=False)
    g = d.groupby('bin').agg(pred=('s', 'mean'), obs=('y', 'mean'))
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    lim = max(g['pred'].max(), g['obs'].max()) * 1.05
    ax.plot([0, lim], [0, lim], color=GREY, linestyle='--', linewidth=1.2, label='perfect calibration')
    ax.plot(g['pred'], g['obs'], color=COBALT, marker='o', linewidth=2, label='model')
    ax.set_xlabel('Predicted probability'), ax.set_ylabel('Observed onset rate'), ax.set_title(title, loc='left')
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_repo(ap_by_repo, prevalence_by_repo, path, title='Average precision by repository'):
    """Horizontal bars of per-repository AP, each with its own random-guessing floor marked."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = pd.concat([ap_by_repo.rename('ap'), prevalence_by_repo.rename('floor')], axis=1).dropna().sort_values('ap')
    fig, ax = plt.subplots(figsize=(6.4, 0.22 * len(d) + 1.2))
    pos = np.arange(len(d))
    ax.barh(pos, d['ap'], color=COBALT, height=0.6, label='model AP')
    ax.scatter(d['floor'], pos, color=BLAZE, marker='|', s=120, label='random guessing', zorder=3)
    ax.set_yticks(pos, [r.split('/')[-1] for r in d.index], fontsize=7)
    ax.set_xlabel('Average precision'), ax.set_title(title, loc='left')
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    # Smoke run of the evaluation code on real data, with XGBoost as a stand-in scorer under grouped cross-validation.
    import json
    from config import RESULTS
    from features import A_COLS, B_COLS, C_COLS
    from models import class_weights, xgboost
    from splits import protocol_b

    cols = A_COLS + B_COLS + C_COLS
    d = pd.read_pickle(RESULTS / 'features.pkl')
    d = d[d['eligible']].reset_index(drop=True)
    X, y, repo = d[cols].to_numpy(), d['y'].to_numpy(), d['repo'].to_numpy()
    s = np.zeros(len(y))
    folds = protocol_b(repo)
    for tr, te in folds:
        s[te] = xgboost(n_estimators=200).fit(X[tr], y[tr], sample_weight=class_weights(y[tr])).predict_proba(X[te])[:, 1]
    report = {'stand_in_model_grouped_cv': evaluate(y, s, thr=threshold_for_budget(s, 0.05)),
              'repo_cluster_ci': bootstrap_ci(y, s, average_precision, groups=repo),
              'folds': [{'test_repos': int(len(set(repo[te]))), 'test_runs': len(te), 'test_onsets': int(y[te].sum())} for _, te in folds]}
    figs = RESULTS / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    plot_pr_curves({'stand-in XGBoost': (y, s)}, figs / 'phase4_smoke_pr.png')
    plot_calibration(y, s, figs / 'phase4_smoke_calibration.png')
    plot_per_repo(per_repo_ap(y, s, repo), pd.Series(y).groupby(repo).mean(), figs / 'phase4_smoke_per_repo.png')
    (RESULTS / 'phase4_smoke.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

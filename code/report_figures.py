"""Redraw every report figure at IEEE column size, as vector PDF, from the saved results (no model is retrained).

Run after every other script (run_all.sh does this). Writes results/report_figures/.
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import average_precision_score, precision_recall_curve

from analysis import label
from config import RESULTS as RES

OUT = RES / 'report_figures'
OUT.mkdir(exist_ok=True)

COL, FULL = 3.45, 7.1  # IEEE column and text width in inches
INK, INK2, GRID = '#191919', '#555555', '#E6E6E6'
BLUE, ORANGE, GREEN, GOLD, PURPLE, GREY = '#1F6BFF', '#FF5A1F', '#00A888', '#D28E05', '#6A4CE2', '#9A9A9A'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'text.color': INK, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42, 'legend.frameon': False})

cv = json.loads((RES / 'cv_results.json').read_text())
oof = dict(np.load(RES / 'cv_oof.npz'))
d = pd.read_pickle(RES / 'features.pkl')
d = d[d['eligible']].reset_index(drop=True)
y = d['y'].to_numpy()
assert len(y) == cv['runs'] and y.sum() == cv['onsets']
for m in ('M3', 'M4', 'M5', 'M6', 'M7'):  # the saved scores must give the reported pooled AP
    assert abs(average_precision_score(y, oof[f'score_{m}']) - cv['summary'][m]['pooled_ap']) < 1e-9, m


def clean(ax, axis):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def box(ax, x, y0, w, h, fc, ec=INK2, lw=0.8, **kw):
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle='round,pad=0,rounding_size=0.04', fc=fc, ec=ec, lw=lw, **kw))


def arrow(ax, a, b, **kw):
    ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7, **kw))


def fig_sequence():
    """The eight curl/curl runs of the Deliverable 2 figure (pattern read from the data)."""
    pat = 'PPFFPPFP'
    fig = plt.figure(figsize=(COL, 0.5))
    ax = fig.add_axes([0, 0, 1, 1])
    w, gap = 0.335, 0.107
    for k, r in enumerate(pat):
        x = k * (w + gap)
        streak = r == 'F' and pat[k - 1] == 'F'
        if r == 'P':
            box(ax, x, 0, w, 0.27, '#e2f6e5', '#0aac23')
        else:
            box(ax, x, 0, w, 0.27, '#f8dada' if streak else '#dc3c3d', '#dc3c3d', hatch='/////' if streak else None)
            ax.text(x + w / 2, 0.33, 'in streak' if streak else 'onset', ha='center', size=7.5, color=INK2 if streak else INK,
                    weight='normal' if streak else 'bold')
        ax.text(x + w / 2, 0.135, 'pass' if r == 'P' else 'fail', ha='center', va='center_baseline', size=8, weight='normal' if r == 'P' or streak else 'bold',
                color='white' if r == 'F' and not streak else INK,
                bbox=dict(fc='#f8dada', ec='none', pad=0.6) if streak else None)
        if k < 7:
            arrow(ax, (x + w + 0.01, 0.135), (x + w + gap - 0.01, 0.135))
    ax.set_xlim(-0.02, 8 * (w + gap) - gap + 0.02), ax.set_ylim(-0.02, 0.47), ax.axis('off')
    save(fig, 'sequence')


def fig_flow():
    fig = plt.figure(figsize=(FULL, 2.2))
    ax = fig.add_axes([0, 0, 1, 1])

    def block(x, y0, w, h, title, body, fc):
        box(ax, x, y0, w, h, fc)
        ax.text(x + w / 2, y0 + h - 0.07, title, ha='center', va='top', weight='bold', size=8.5)
        ax.text(x + w / 2, y0 + h - 0.25, body, ha='center', va='top', size=8, color=INK2, linespacing=1.15)

    h, y1 = 0.56, 1.62
    for x, t, b, c in [(0, 'Raw data', '303,079 rows\n38 columns, 32 projects', '#efefef'),
                       (1.83, 'Order and label', '136,831 runs after a pass\n3,786 first failures (2.8%)', '#efefef'),
                       (3.66, 'Leak checks', 'creation-time order, finished\nruns only, rerun count removed', '#efefef'),
                       (5.49, '31 features', 'change (9), trigger (10),\nhistory (12)', '#dbe9fb')]:
        block(x, y1, 1.61, h, t, b, c)
    for x in (1.61, 3.44, 5.27):
        arrow(ax, (x + 0.01, y1 + h / 2), (x + 0.21, y1 + h / 2))
    box(ax, 0, 0.02, 5.27, 1.36, 'white', BLUE, 1.2)
    ax.text(0.1, 1.31, 'Grouped 5-fold cross-validation over all 136,831 runs', va='top', weight='bold', size=8.5, color=BLUE)
    block(0.12, 0.12, 1.5, 0.98, 'Training projects', 'about 26 projects\n\ninner 3-fold CV by\nproject chooses settings\nand threshold', '#efefef')
    block(1.88, 0.12, 1.5, 0.98, 'Models', 'M0 to M2: rules\nM3: network, no history\nM4, M5: forest, XGBoost\nM6: neural network\nM7: logistic regression', '#dbe9fb')
    block(3.64, 0.12, 1.5, 0.98, 'Held-out projects', 'about 6 unseen projects,\nscored once\n\nevery run is tested\nexactly once', '#fde3d6')
    arrow(ax, (1.63, 0.6), (1.87, 0.6)), arrow(ax, (3.39, 0.6), (3.63, 0.6)), arrow(ax, (5.28, 0.6), (5.48, 0.6))
    block(5.49, 0.02, 1.61, 1.36, 'Scores and tests', 'average precision\nprecision, recall, top 1%, 5%\nbootstrap intervals\nWilcoxon with Holm\nPlatt calibration\ngradient check\nshuffled labels\ntime checks', '#e2f6e5')
    ax.plot([6.295, 6.295, 2.63], [y1 - 0.01, 1.5, 1.5], color=INK2, lw=0.8)
    arrow(ax, (2.63, 1.5), (2.63, 1.39))
    ax.set_xlim(-0.02, 7.12), ax.set_ylim(0, 2.2), ax.axis('off')
    save(fig, 'flow')


def fig_onset_by_repo():
    g = d.groupby('repo')['y'].agg(['size', 'mean'])
    rate = 100 * g.loc[g['size'] >= 500, 'mean'].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    x = np.arange(len(rate))
    ax.bar(x, rate, width=0.72, color=BLUE)
    ax.axhline(100 * y.mean(), color='#dc3c3d', lw=0.9, ls='--')
    ax.text(len(rate) - 0.5, 3.6, 'all eligible runs: 2.8%', ha='right', color='#dc3c3d', size=8)
    ax.set_xticks(x, [r.split('/')[-1] for r in rate.index], rotation=90, fontsize=7)
    ax.set_ylabel('First-failure rate (%)'), ax.set_xlim(-0.6, len(rate) - 0.4), ax.tick_params(axis='x', length=0)
    clean(ax, 'y')
    save(fig, 'onset_by_repo')


SHORT = {'M1': 'M1 copy last result', 'M3': 'M3 no history', 'M4': 'M4 random forest', 'M5': 'M5 XGBoost', 'M6': 'M6 neural network', 'M7': 'M7 logistic regr.'}
COLOR = {'M1': GREY, 'M3': PURPLE, 'M4': GOLD, 'M5': ORANGE, 'M7': GREEN, 'M6': BLUE}


def fig_folds():
    names = ['M3', 'M4', 'M5', 'M7', 'M6']
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    x, w = np.arange(5), 0.16
    for i, n in enumerate(names):
        ax.bar(x + (i - 2) * w, [f[n]['ap'] for f in cv['folds']], width=w * 0.92, color=COLOR[n], label=SHORT[n])
    ax.hlines([f['prevalence'] for f in cv['folds']], x - 0.4, x + 0.4, color=INK, lw=1.1, label='random guessing', zorder=3)
    ax.set_xticks(x, [f'Fold {f["fold"]}' for f in cv['folds']]), ax.set_ylabel('Average precision'), ax.set_ylim(0, 0.4)
    clean(ax, 'y')
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.46, 1.0), columnspacing=0.9, handlelength=1.2, handletextpad=0.4)
    save(fig, 'folds')


def fig_pr():
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for n in ('M1', 'M3', 'M4', 'M5', 'M7', 'M6'):
        p, r, _ = precision_recall_curve(y, oof[f'score_{n}'])
        ax.plot(r, p, color=COLOR[n], lw=1.2, label=f'{SHORT[n]} ({cv["summary"][n]["pooled_ap"]:.3f})')
    ax.axhline(y.mean(), color=INK, ls='--', lw=0.8, label=f'random guessing ({y.mean():.3f})')
    ax.set_xlabel('Recall'), ax.set_ylabel('Precision'), ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    clean(ax, 'both')
    ax.legend(title='Pooled AP in brackets', title_fontsize=7.5, loc='upper right', handlelength=1.4)
    save(fig, 'pr')


def fig_per_repo():
    ap = pd.Series(cv['per_repo_ap']['M6'])
    t = pd.concat([ap.rename('ap'), d.groupby('repo')['y'].mean().rename('floor')], axis=1).dropna().sort_values('ap', ascending=False)
    assert len(t) == 28
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    x = np.arange(len(t))
    ax.bar(x, t['ap'], color=BLUE, width=0.72, label='network')
    ax.scatter(x, t['floor'], color=ORANGE, marker='_', s=34, lw=1.6, label='random guessing', zorder=3)
    ax.set_xticks(x, [r.split('/')[-1] for r in t.index], rotation=90, fontsize=7)
    ax.set_ylabel('Average precision'), ax.set_xlim(-0.6, len(t) - 0.4), ax.tick_params(axis='x', length=0), ax.legend()
    clean(ax, 'y')
    save(fig, 'per_repo')


def fig_ablations():
    a = json.loads((RES / 'ablations.json').read_text())
    names = {'1 groups: A only': 'A only', '1 groups: A+B': 'A and B', '1 groups: A+B+C (final)': 'A, B and C (final)',
             '1 groups: A+B+C without repository prior': 'without project prior', '1 groups: C only': 'C only',
             '2 window: none': 'no window', '2 window: last 5 runs': 'last 5 runs', '2 window: last 10 runs': 'last 10 runs',
             '2 window: last 20 runs': 'last 20 runs', '3 weighting: off': 'class weights off',
             '5 minimum history: 5 earlier runs': 'at least 5 earlier runs', '5 minimum history: 10 earlier runs': 'at least 10 earlier runs'}
    colour = {'1': BLUE, '2': GREEN, '3': GOLD, '5': PURPLE}
    fig, ax = plt.subplots(figsize=(COL * 0.92, 2.35))
    pos, p, last = [], 0.0, None
    for k in names:
        p += 1.0 if last in (None, k[0]) else 1.5
        pos.append(-p)
        last = k[0]
    for q, k in zip(pos, names):
        v, (lo, hi) = a[k]['pooled_ap'], a[k]['pooled_ap_ci_by_repository']
        ax.barh(q, v, color=colour[k[0]], height=0.7)
        ax.errorbar(v, q, xerr=[[v - lo], [hi - v]], fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.8, capthick=0.7)
        ax.scatter(a[k]['prevalence'], q, marker='|', s=38, color=ORANGE, lw=1.4, zorder=3)
    ax.set_yticks(pos, names.values()), ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Pooled average precision, 95% interval'), ax.set_ylim(min(pos) - 0.6, -0.4)
    clean(ax, 'x')
    save(fig, 'ablations')


def fig_error():
    e = json.loads((RES / 'error_analysis.json').read_text())
    imp, table = e['permutation_importance'], e['slices']
    groups = [(b.replace('group ', 'all of '), v) for b, v in imp.items() if b.startswith('group')]
    feats = [(label(b).replace('event: push', 'push event'), v) for b, v in imp.items() if not b.startswith('group')][:9]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.5), gridspec_kw={'wspace': 0.62})
    pos = np.r_[-np.arange(len(groups)), -np.arange(len(feats)) - len(groups) - 0.6]
    rows = groups + feats
    a1.barh(pos, [v['mean_ap_drop'] for _, v in rows], xerr=[v['sd_over_folds'] for _, v in rows],
            color=[ORANGE] * len(groups) + [BLUE] * len(feats), height=0.7, error_kw={'lw': 0.7, 'ecolor': INK2})
    a1.set_yticks(pos, [n for n, _ in rows]), a1.set_xlabel('Drop in average precision when shuffled')
    a1.set_title('(a) Inputs the network relied on', loc='left', fontsize=8.5)
    nice = [('trigger', 'push', 'push'), ('trigger', 'pull_request', 'pull request'), ('trigger', 'schedule', 'schedule'), ('trigger', 'other', 'other triggers'),
            ('commit', 'same commit as previous run', 'same commit'), ('commit', 'new commit', 'new commit'),
            ('earlier finished runs', 'under 20', 'under 20 earlier runs'), ('earlier finished runs', '20 to 99', '20 to 99 earlier runs'),
            ('earlier finished runs', '100 to 499', '100 to 499 earlier runs'), ('earlier finished runs', '500 or more', '500 or more earlier runs'),
            ('project size (eligible runs)', 'under 2,000', 'project under 2,000 runs'), ('project size (eligible runs)', '2,000 to 6,000', 'project 2,000 to 6,000 runs'),
            ('project size (eligible runs)', 'over 6,000', 'project over 6,000 runs')]
    pos, p, last = [], 0.0, None
    for g, _, _ in nice:
        p += 1.0 if last in (None, g) else 1.5
        pos.append(-p)
        last = g
    a2.barh(pos, [table[g][k]['lift_M6'] for g, k, _ in nice], color=BLUE, height=0.7)
    a2.axvline(1, color=INK2, ls='--', lw=0.8)
    a2.set_yticks(pos, [f'{n} ({table[g][k]["onsets"]:,})' for g, k, n in nice]), a2.set_xlabel('Lift over random guessing')
    a2.set_title('(b) Lift by slice, with first failures in brackets', loc='left', fontsize=8.5)
    for ax in (a1, a2):
        clean(ax, 'x'), ax.tick_params(axis='y', length=0)
    save(fig, 'error_analysis')


def fig_calibration():
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw={'wspace': 0.42})
    for ax, key, title in zip(axes, ('score_M6', 'platt_M6'), ('(a) Raw scores', '(b) After Platt scaling')):
        t = pd.DataFrame({'y': y, 's': oof[key]})
        g = t.groupby(pd.qcut(t['s'].rank(method='first'), 10, labels=False)).mean()
        lim = g.to_numpy().max() * 1.08
        ax.plot([0, lim], [0, lim], color=INK2, ls='--', lw=0.8)
        ax.plot(g['s'], g['y'], color=BLUE, marker='o', ms=2.8, lw=1.2)
        ax.set_xlim(0, lim), ax.set_ylim(0, lim), ax.set_aspect('equal')
        ax.set_xlabel('Predicted score'), ax.set_title(title, loc='left', fontsize=8)
        ax.locator_params(nbins=4), clean(ax, 'both')
    axes[0].set_ylabel('Observed rate')
    save(fig, 'calibration')


def fig_learning():
    c = json.loads((RES / 'extra_checks.json').read_text())['learning_curves']
    x = np.arange(1, c['epochs'] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.5), gridspec_kw={'wspace': 0.5})
    for ax, key, title in zip(axes, ('train_loss', 'heldout_ap'), ('(a) Training loss', '(b) AP, unseen projects')):
        for v in c[key]:
            ax.plot(x, v, color=BLUE, lw=0.6, alpha=0.35)
        ax.plot(x, np.mean(c[key], axis=0), color=BLUE, lw=1.6)
        ax.set_xlabel('Epoch'), ax.set_title(title, loc='left', fontsize=8), ax.set_xticks([1, 5, 10, 15, 20]), ax.set_xlim(0.5, 20.5)
        clean(ax, 'both')
    axes[1].set_ylim(0, 0.4)
    save(fig, 'learning')


if __name__ == '__main__':
    for f in (fig_sequence, fig_flow, fig_onset_by_repo, fig_folds, fig_pr, fig_per_repo, fig_ablations, fig_error, fig_calibration, fig_learning):
        f()
    print('figures written to', OUT)

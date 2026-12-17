"""Figures for the Deliverable 3 report. Run from report/: ../code/.venv/bin/python make_figures.py

fig_flow.png  the whole approach as a block schematic (drawn here)
cv_per_repo_wide.png  network AP per project as a wide bar chart (drawn here from ../code/results)
fig3_onset_by_repo.png  first-failure rate per project, the Deliverable 2 figure redrawn with larger fonts
The other figures are copied from the experiment outputs in ../code/results/figures and ../deliverable2/figures.
"""
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2 = '#191919', '#555555'
BLUE, BLUE_LT, ORANGE_LT, GRAY_LT, GREEN_LT = '#257de0', '#dbe9fb', '#fde3d6', '#efefef', '#e2f6e5'
plt.rcParams.update({'font.family': 'Trebuchet MS', 'font.size': 7.5, 'text.color': INK})
W = 6.7  # text width in inches


def box(ax, x, y, w, h, title, body, fc, ec=INK2, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 0.09, title, ha='center', va='top', weight='bold', size=7.8)
    ax.text(x + w / 2, y + h - 0.30, body, ha='center', va='top', size=6.9, color=INK2, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9, shrinkA=0, shrinkB=0))


def fig_flow():
    fig, ax = plt.subplots(figsize=(W, 3.35))
    h1, y1 = 0.95, 2.35
    top = [(0.0, 'Raw data', '303,079 rows\n38 columns\n32 projects', GRAY_LT),
           (1.72, 'Order and label', '136,831 runs after a pass\n3,786 first failures\n(2.8%)', GRAY_LT),
           (3.44, 'Leak checks', 'creation-time order\nfinished runs only\nrerun count removed', GRAY_LT),
           (5.16, '31 features', 'change (9)\ntrigger (10)\nhistory (12)', BLUE_LT)]
    for x, t, b, c in top:
        box(ax, x, y1, 1.54, h1, t, b, c)
    for x in (1.54, 3.26, 4.98):
        arrow(ax, x + 0.01, y1 + h1 / 2, x + 0.17, y1 + h1 / 2)
    # outer cross-validation frame
    ax.add_patch(FancyBboxPatch((0.0, 0.05), 4.98, 2.05, boxstyle='round,pad=0,rounding_size=0.06', fc='white', ec=BLUE, lw=1.4))
    ax.text(0.12, 1.96, 'Grouped 5-fold cross-validation over all 136,831 runs', va='top', weight='bold', size=7.8, color=BLUE)
    box(ax, 0.15, 0.25, 1.45, 1.45, 'Training projects', 'about 26 projects\n\ninner 3-fold CV\nby project chooses\nsettings and threshold', GRAY_LT)
    box(ax, 1.78, 0.25, 1.45, 1.45, 'Models', 'M0 to M2: rules\nM3: net, no history\nM4, M5: forest, XGBoost\nM6: neural network\nM7: logistic regression', BLUE_LT)
    box(ax, 3.41, 0.25, 1.42, 1.45, 'Held-out projects', 'about 6 unseen\nprojects, scored once\n\nevery run is\ntested exactly once', ORANGE_LT)
    arrow(ax, 1.61, 0.975, 1.77, 0.975); arrow(ax, 3.24, 0.975, 3.40, 0.975)
    box(ax, 5.16, 0.25, 1.54, 1.85, 'Scores and tests', 'average precision\nprecision, recall\ntop 1% and 5%\nbootstrap intervals\nWilcoxon + Holm\nPlatt calibration\ngradient check\nshuffled labels\ntime folds', GREEN_LT)
    arrow(ax, 4.99, 1.07, 5.15, 1.07)
    ax.annotate('', (2.49, 2.11), (5.93, y1 - 0.01), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9, connectionstyle='angle,angleA=-90,angleB=0,rad=0', shrinkA=0, shrinkB=0))
    ax.set_xlim(-0.02, 6.72); ax.set_ylim(0.0, 3.32); ax.axis('off')
    fig.savefig('figures/fig_flow.png', dpi=300, bbox_inches='tight', pad_inches=0.02)


def fig_per_repo_wide():
    """Network AP per project (at least 5 onsets) with each project's random-guess level, short enough to centre."""
    import json
    import numpy as np
    import pandas as pd
    d = pd.read_pickle('../code/results/features.pkl')
    d = d[d['eligible']]
    ap = pd.Series(json.load(open('../code/results/cv_results.json'))['per_repo_ap']['M6'])
    t = pd.concat([ap.rename('ap'), d.groupby('repo')['y'].mean().rename('floor')], axis=1).dropna().sort_values('ap', ascending=False)
    fig, ax = plt.subplots(figsize=(6.8, 2.5))
    x = np.arange(len(t))
    ax.bar(x, t['ap'], color='#1F6BFF', width=0.7, label='network AP')
    ax.scatter(x, t['floor'], color='#FF5A1F', marker='_', s=120, linewidths=2, label='random guessing', zorder=3)
    ax.set_xticks(x, [r.split('/')[-1] for r in t.index], rotation=60, ha='right', fontsize=6.5)
    ax.set_ylabel('Average precision', fontsize=8)
    ax.tick_params(axis='y', labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis='y', color='#E6E6E6', linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig('figures/cv_per_repo_wide.png', dpi=200)


def fig_onset_by_repo():
    """First-failure rate per project with at least 500 eligible runs (data from Deliverable 2), larger labels."""
    import json
    reps = json.load(open('../deliverable2/figures/onset_by_repo.json'))
    fig, ax = plt.subplots(figsize=(W, 2.3))
    xs = range(len(reps))
    ax.bar(xs, [100 * r['onset_rate'] for r in reps], width=0.72, color=BLUE)
    ax.axhline(2.8, color='#dc3c3d', lw=1, ls='--')
    ax.text(len(reps) - 0.5, 3.6, 'all eligible runs: 2.8%', ha='right', color='#dc3c3d', size=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r['repo'].split('/')[-1] for r in reps], rotation=60, ha='right', size=8.5)
    ax.set_ylabel('First-failure rate (%)', size=9.5)
    ax.tick_params(axis='y', labelsize=9)
    ax.set_xlim(-0.6, len(reps) - 0.4)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color='#e6e6e6', lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', length=0)
    fig.savefig('figures/fig3_onset_by_repo.png', dpi=300, bbox_inches='tight', pad_inches=0.02)


if __name__ == '__main__':
    fig_flow()
    fig_onset_by_repo()
    fig_per_repo_wide()
    for src in ('../code/results/figures/cv_folds.png', '../code/results/figures/cv_pr.png', '../code/results/figures/ablations.png',
                '../code/results/figures/cv_calibration_M6.png', '../code/results/figures/cv_calibration_M6_platt.png',
                '../code/results/figures/error_analysis.png', '../code/results/figures/cv_per_repo_M6.png',
                '../deliverable2/figures/fig1_sequence.png', '../deliverable2/figures/fig4_onset_by_repo.png'):
        shutil.copy(src, 'figures/')
    print('figures written')

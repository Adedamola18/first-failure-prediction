"""Draw the four Deliverable 2 figures into figures/. Run stats.py first (it writes figures/onset_by_repo.json)."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from stats import load, sequences

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, BLUE_LT = '#257de0', '#cce3fd'
ORANGE, ORANGE_LT = '#f47230', '#fde3d6'
GOOD, GOOD_LT = '#0aac23', '#e2f6e5'
CRIT, CRIT_LT = '#dc3c3d', '#f8dada'
GRAY_LT = '#efefef'
plt.rcParams.update({'font.family': 'Trebuchet MS', 'font.size': 8, 'text.color': INK,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})
W = 6.7  # text width in inches (A4, 2 cm margins)


def box(ax, x, y, w, h, text, fc, ec, tc=INK, hatch=None, weight='normal', size=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=fc, ec=ec, lw=1.2, hatch=hatch))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', color=tc, weight=weight, size=size)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.8, shrinkA=0, shrinkB=0))


def fig1():
    """Eight real consecutive runs of one curl/curl workflow."""
    runs = sequences(load())['97710324.0']
    pat = ['success', 'success', 'failure', 'failure', 'success', 'success', 'failure', 'success']
    c = [r['conclusion'] for r in runs]
    i = next(i for i in range(len(c) - 7) if c[i:i + 8] == pat)
    seq = runs[i:i + 8]
    fig, ax = plt.subplots(figsize=(W, 0.8))
    w, gap = 0.72, 0.28
    for k, r in enumerate(seq):
        x = k * (w + gap)
        prev_fail = k > 0 and seq[k - 1]['conclusion'] == 'failure'
        if r['conclusion'] == 'success':
            box(ax, x, 0.35, w, 0.45, 'pass', GOOD_LT, GOOD)
        elif prev_fail:
            box(ax, x, 0.35, w, 0.45, 'FAIL', CRIT_LT, CRIT, hatch='////')
            ax.text(x + w / 2, 0.95, 'in streak', ha='center', size=7, color=INK2)
        else:
            box(ax, x, 0.35, w, 0.45, 'FAIL', CRIT, CRIT, tc='white', weight='bold')
            ax.text(x + w / 2, 0.95, 'onset (y = 1)', ha='center', size=7, color=INK, weight='bold')
        if k < 7:
            arrow(ax, x + w + 0.03, 0.575, x + w + gap - 0.03, 0.575)
    ax.set_xlim(-0.05, 8 * (w + gap) - gap + 0.05); ax.set_ylim(0.3, 1.15); ax.axis('off')
    fig.savefig('figures/fig1_sequence.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
    return seq[0]['run_started_at'][:10], seq[-1]['run_started_at'][:10]


def fig2():
    """Accuracy of the two no-learning rules on every-run prediction, next to the onsets they find."""
    fig, ax = plt.subplots(figsize=(W, 0.95))
    names, acc = ['Repeat last outcome', 'Always predict pass'], [94.8, 94.1]
    ax.barh(names, acc, height=0.5, color=BLUE)
    for y, a in enumerate(acc):
        ax.text(a + 1, y, f'{a:.1f}% accurate', va='center', color=INK)
        ax.text(122, y, 'onsets found: 0 of 3,786', va='center', color=CRIT, weight='bold')
    ax.set_xlim(0, 165); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Accuracy on every-run prediction (%)', size=7)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.tick_params(left=False); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.savefig('figures/fig2_accuracy_trap.png', dpi=300, bbox_inches='tight', pad_inches=0.02)


def fig3():
    """Pipeline from the source file to the reported metrics."""
    fig, ax = plt.subplots(figsize=(W, 1.15))
    steps = [('303,079\nrows', GRAY_LT, INK2), ('189,463\nruns', BLUE_LT, BLUE),
             ('145,839\npass or fail', BLUE_LT, BLUE), ('136,831\neligible', BLUE_LT, BLUE),
             ('features\nA, B, C', BLUE_LT, BLUE), ('models\nM0 to M5', BLUE_LT, BLUE)]
    w, h, gap, y = 1.22, 0.5, 0.2, 0.45
    for k, (t, fc, ec) in enumerate(steps):
        box(ax, k * (w + gap), y, w, h, t, fc, ec, size=6.5)
        if k: arrow(ax, k * (w + gap) - gap + 0.02, y + h / 2, k * (w + gap) - 0.02, y + h / 2)
    xp = 6 * (w + gap) + 0.15
    box(ax, xp, 0.85, 1.2, 0.42, 'Protocol A\nby time', BLUE_LT, BLUE, size=6.5)
    box(ax, xp, 0.13, 1.2, 0.42, 'Protocol B\nnew repos', ORANGE_LT, ORANGE, size=6.5)
    xm = xp + 1.2 + 0.3
    box(ax, xm, y, 1.45, h, 'average\nprecision', INK, INK, tc='white', size=6.5)
    x5 = 5 * (w + gap) + w
    arrow(ax, x5 + 0.02, y + h / 2, xp - 0.02, 1.06); arrow(ax, x5 + 0.02, y + h / 2, xp - 0.02, 0.34)
    arrow(ax, xp + 1.22, 1.06, xm - 0.02, y + h / 2); arrow(ax, xp + 1.22, 0.34, xm - 0.02, y + h / 2)
    ax.set_xlim(-0.05, xm + 1.5); ax.set_ylim(0.05, 1.35); ax.axis('off')
    fig.savefig('figures/fig3_pipeline.png', dpi=300, bbox_inches='tight', pad_inches=0.02)


def fig4():
    """Onset rate by repository for repositories with at least 500 eligible runs."""
    reps = json.load(open('figures/onset_by_repo.json'))
    fig, ax = plt.subplots(figsize=(W, 1.5))
    xs = range(len(reps))
    ax.bar(xs, [100 * r['onset_rate'] for r in reps], width=0.72, color=BLUE)
    ax.axhline(2.8, color=CRIT, lw=1, ls='--')
    ax.text(len(reps) - 0.5, 3.4, 'all eligible runs: 2.8%', ha='right', color=CRIT, size=7)
    ax.set_xticks(list(xs)); ax.set_xticklabels([r['repo'].split('/')[-1] for r in reps], rotation=60, ha='right', size=6.5)
    ax.set_ylabel('Onset rate (%)'); ax.set_xlim(-0.6, len(reps) - 0.4)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis='x', length=0)
    fig.savefig('figures/fig4_onset_by_repo.png', dpi=300, bbox_inches='tight', pad_inches=0.02)


def fig5():
    """Implementation plan: eight ordered steps in two rows, colored by phase."""
    H = 1.95
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    VIOLET, VIOLET_LT = '#6a4ce2', '#e6e1fb'
    steps = [('Data preparation', 'integrity checks', BLUE_LT, BLUE), ('Eligible set', 'unit tests', BLUE_LT, BLUE),
             ('History features', 'leakage tests', BLUE_LT, BLUE), ('Evaluation code', 'metrics, bootstrap, plots', GRAY_LT, INK2),
             ('Baselines', 'M0 to M3', ORANGE_LT, ORANGE), ('Proposed model', 'M4, M5, Protocol A', ORANGE_LT, ORANGE),
             ('Transfer', 'Protocol B, ablations', ORANGE_LT, ORANGE), ('Write-up', 'report, slides, code', VIOLET_LT, VIOLET)]
    bw, bh, gap = 1.43, 0.52, 0.27
    rows = [1.2, 0.2]
    def pos(i): return 0.03 + (i % 4) * (bw + gap), rows[i // 4]
    for i, (t, sub, fc, ec) in enumerate(steps):
        x, y = pos(i)
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle='round,pad=0,rounding_size=0.06', fc=fc, ec=ec, lw=1.2))
        ax.text(x + 0.09, y + bh / 2, str(i + 1), ha='left', va='center', size=11, weight='bold', color=ec)
        ax.text(x + 0.3, y + bh * 0.64, t, ha='left', va='center', size=7.5, weight='bold')
        ax.text(x + 0.3, y + bh * 0.3, sub, ha='left', va='center', size=6.5, color=INK2)
        if i % 4:
            arrow(ax, x - gap + 0.03, y + bh / 2, x - 0.03, y + bh / 2)
    for label, i in (('DATA', 0), ('EVALUATION', 3), ('MODELS', 4), ('WRITE-UP', 7)):
        x, y = pos(i)
        ax.text(x, y + bh + 0.07, label, size=6.5, weight='bold', color=INK2)
    x4, y4 = pos(3); x5, y5 = pos(4); ymid = rows[0] - 0.13
    ax.plot([x4 + bw / 2, x4 + bw / 2, x5 + bw / 2], [y4, ymid, ymid], color=INK2, lw=0.8)
    arrow(ax, x5 + bw / 2, ymid, x5 + bw / 2, y5 + bh + 0.02)
    fig.savefig('figures/fig5_plan.png', dpi=300)


if __name__ == '__main__':
    print('fig1 dates', fig1()); fig2(); fig3(); fig4(); fig5(); print('done')

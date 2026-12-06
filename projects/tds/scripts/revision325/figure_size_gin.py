"""R325 figures for the explicit-size design (H2).

Writes into papers/submission_325/common/figures/:
  fig_size_gin.pdf   Figure 2: (a) why mean/max pooling loses graph size, (b) the three GIN readouts,
                     (c) test-split graph size by class in both cohorts (data: results/319 counts + results/317 splits)
  readout_size.pdf   Results figure paired with Figure 2: AP of GIN-0, GIN-size, GIN-sum, MLP and the four-count LR
                     per cohort, with the test prevalence (AP of a random ranking)
Usage: python scripts/revision325/figure_size_gin.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / 'papers/submission_325/common/figures'
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
POS, NEG, EDGE, BOX, ACCENT = '#b2473e', '#3f6f8f', '#31526b', '#edf5f9', '#d08c1f'


def ring(ax, cx, cy, r, n, color):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = cx + r * np.cos(ang), cy + r * np.sin(ang)
    for i in range(n):
        ax.plot([xs[i], xs[(i + 1) % n]], [ys[i], ys[(i + 1) % n]], color='#888888', lw=0.8, zorder=1)
    for x, y in zip(xs, ys):
        ax.add_patch(Circle((x, y), 0.055 if n < 10 else 0.035, color=color, zorder=2))


def box(ax, x, y, w, h, text, fc=BOX, ec=EDGE, size=8, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01', fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, weight=weight)


def arrow(ax, x0, y0, x1, y1, color='black'):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops={'arrowstyle': '->', 'color': color, 'lw': 0.9, 'shrinkA': 0, 'shrinkB': 0})


def size_table():
    counts = pd.read_csv(PROJECT / 'results/319/cutoff_admissible_counts.csv')
    frames = []
    for cohort, name in (('original', 'original_population.csv'), ('horizon7', 'horizon7_population.csv')):
        pop = pd.read_csv(PROJECT / 'results/317' / name)[['sample_id', 'split']]
        frames.append(counts[counts.cohort == cohort].merge(pop, on='sample_id', validate='1:1'))
    d = pd.concat(frames)
    return d[d.split == 'test']


def figure_size_gin():
    fig = plt.figure(figsize=(9.4, 6.0))
    ax_a = fig.add_axes([0.01, 0.52, 0.40, 0.46])
    ax_b = fig.add_axes([0.43, 0.52, 0.56, 0.46])
    ax_c = fig.add_axes([0.08, 0.07, 0.90, 0.36])

    # (a) two ring graphs: every node has degree 2, so mean and max pooling are identical; sum differs.
    ax = ax_a
    ax.set(xlim=(0, 4), ylim=(0, 4.4))
    ax.axis('off')
    ax.text(0.0, 4.35, '(a) Mean and max pooling do not see graph size', fontsize=10, weight='bold', va='top')
    ring(ax, 0.75, 2.75, 0.42, 6, NEG)
    ring(ax, 0.75, 1.05, 0.62, 24, POS)
    ax.text(0.75, 2.12, '6 nodes', ha='center', fontsize=8)
    ax.text(0.75, 0.25, '24 nodes', ha='center', fontsize=8)
    for y in (2.75, 1.05):
        arrow(ax, 1.5, y, 1.85, y)
    ax.text(1.9, 3.2, 'every node has degree 2,\nso every node embedding\nis the same vector $h$', fontsize=7.5, va='center')
    ax.text(1.9, 2.55, 'mean = $h$,  max = $h$\nsum = $6h$', fontsize=8, va='center')
    ax.text(1.9, 0.85, 'mean = $h$,  max = $h$\nsum = $24h$', fontsize=8, va='center')
    ax.text(1.9, 1.75, 'mean–max readout:\nsame input to the head', fontsize=8, va='center', color=ACCENT, weight='bold')

    # (b) the three readouts compared in the study (head input sizes as in the code).
    ax = ax_b
    ax.set(xlim=(0, 10), ylim=(0, 4.4))
    ax.axis('off')
    ax.text(0.0, 4.35, '(b) Three GIN readouts: only the input to the head differs', fontsize=10, weight='bold', va='top')
    box(ax, 0.0, 1.4, 1.5, 1.2, 'contract\ngraph', size=8)
    box(ax, 1.9, 1.4, 1.8, 1.2, 'two GIN\nlayers\n(width 48)', size=8)
    arrow(ax, 1.5, 2.0, 1.9, 2.0)
    rows = [
        (3.35, 'GIN-0', '[mean ‖ max ‖ chain]  (99)', BOX),
        (2.05, 'GIN-size', '[mean ‖ max ‖ chain ‖ log|V|, log|E|]  (101)', '#fbecd2'),
        (0.75, 'GIN-sum', '[mean ‖ max ‖ sum ‖ chain]  (147)', '#fbecd2'),
    ]
    for y, name, text, fc in rows:
        arrow(ax, 3.7, 2.0, 4.25, y + 0.3)
        ax.text(4.3, y + 0.62, name, fontsize=8.5, weight='bold')
        box(ax, 4.3, y, 4.6, 0.55, text, fc=fc, size=7.6)
        arrow(ax, 8.9, y + 0.28, 9.25, y + 0.28)
        ax.text(9.3, y + 0.28, 'head\n→ score', fontsize=7, va='center')
    ax.text(4.3, 0.12, 'shaded: the graph-size signal reaches the head directly\n(log counts standardized on training contracts; sum pooling grows with |V|)',
            fontsize=7.3, color='#555555')

    # (c) data: test-split graph size by class.
    d = size_table()
    groups = [('original', 'retained_nodes', 'Archived\nretained nodes'), ('original', 'full_history_nodes', 'Archived\nfull-history nodes'),
              ('horizon7', 'retained_nodes', 'Seven-day\nretained nodes'), ('horizon7', 'full_history_nodes', 'Seven-day\nfull-history nodes')]
    ax = ax_c
    pos_x = []
    for i, (cohort, col, _) in enumerate(groups):
        for j, (lab, color) in enumerate(((1, POS), (0, NEG))):
            v = np.log10(1 + d[(d.cohort == cohort) & (d.label == lab)][col].to_numpy())
            x = i * 3 + j
            pos_x.append(x)
            bp = ax.boxplot(v, positions=[x], widths=0.7, patch_artist=True, showfliers=False,
                            medianprops={'color': 'black'}, whiskerprops={'color': color}, capprops={'color': color})
            bp['boxes'][0].set(facecolor=color, alpha=0.55, edgecolor=color)
            ax.text(x + 0.4, np.median(v), f'{np.expm1(np.median(v) * np.log(10)):.0f}', ha='left', va='center', fontsize=7)
    ax.set_xticks([i * 3 + 0.5 for i in range(4)], [g[2] for g in groups])
    ax.set_yticks([0, 1, 2, 3, 4], ['1', '10', '100', '1k', '10k'])
    ax.set_ylabel('Count (log scale)')
    ax.set_ylim(0, 4.9)
    ax.set_xlim(-0.8, 10.8)
    ax.axvline(5, color='#bbbbbb', lw=0.8)
    ax.grid(axis='y', alpha=0.2)
    ax.plot([], [], 's', color=POS, alpha=0.6, label='positive (category 0)')
    ax.plot([], [], 's', color=NEG, alpha=0.6, label='other categories')
    ax.legend(loc='upper center', fontsize=7.5, frameon=False, ncol=2)
    ax.set_title('(c) Test-split graph size by class (numbers: medians)', fontsize=10, weight='bold', loc='left')
    fig.savefig(OUT / 'fig_size_gin.pdf', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(OUT / 'fig_size_gin.svg', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


def readout_size():
    s = pd.read_csv(PROJECT / 'results/323/score_summary.csv')
    row = lambda c, a: s[(s.cohort == c) & (s.arm == a)].iloc[0]
    arms = {'original': ['gin_bce', 'gin_size', 'gin_sum', 'summary_mlp', 'count_only'],
            'horizon7': ['gin0', 'gin_size', 'gin_sum', 'mlp_full', 'count_only']}
    labels = ['GIN-0', 'GIN-size', 'GIN-sum', 'MLP', '4-count LR']
    colors = ['#7496aa', '#d08c1f', '#d9a65a', '#9b7085', '#658a62']
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.4), sharey=True)
    for ax, cohort, title in zip(axs, ('original', 'horizon7'), ('Archived', 'Seven-day')):
        pts = [row(cohort, a) for a in arms[cohort]]
        ap = [p.ap_mean for p in pts]
        sd = [0 if pd.isna(p.ap_std) else p.ap_std for p in pts]
        ax.bar(range(5), ap, yerr=sd, color=colors, capsize=2.5, error_kw={'lw': 0.8})
        ax.axhline(pts[0].prevalence, color='black', ls='--', lw=1, label='Test prevalence')
        for i, v in enumerate(ap):
            ax.text(i, v + max(sd[i], 0) + 0.02, f'{v:.3f}', ha='center', fontsize=7)
        top = max(ap[0] + sd[0], ap[1] + sd[1]) + 0.09
        ax.annotate('', (1, top), (0, top), arrowprops={'arrowstyle': '->', 'color': ACCENT, 'lw': 1.3,
                                                        'connectionstyle': 'arc3,rad=-0.35'})
        ax.text(0.5, top + 0.1, f'+size: {ap[1] - ap[0]:+.3f}', ha='center', fontsize=7.5, color=ACCENT)
        ax.set_xticks(range(5), labels, rotation=30, ha='right')
        ax.set_title(title)
        ax.set_ylim(0, 1.3)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axs[0].set_ylabel('Average precision')
    axs[0].legend(frameon=False, loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'readout_size.pdf')
    plt.close(fig)


if __name__ == '__main__':
    figure_size_gin()
    readout_size()
    print('figures written to', OUT)

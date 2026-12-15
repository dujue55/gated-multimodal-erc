"""Draw figures/results.png from the results/ CSV files (copied from the notebook output).

Usage: python figures/plot_results.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folds = pd.read_csv(os.path.join(ROOT, 'results', 'macro_f1_per_fold.csv'))
summary = pd.read_csv(os.path.join(ROOT, 'results', 'summary.csv'), index_col='setting')

INK, MUTED, GRID = '#1f1f1d', '#6b6a66', '#e6e6e3'
E2V_C, WAVLM_C, SINGLE_C = '#2a78d6', '#eb6834', '#b4b3ae'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'axes.linewidth': 0.8,
    'xtick.color': MUTED, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})

# Fusion methods, each run with both speech encoders. Ablations are in the README only.
METHODS = [
    ('Fixed 0.5 average', 'Fixed Fusion'),
    ('Static gate', 'Static Gate'),
    ('Concatenation', 'Concat Fusion'),
    ('Concat + projection', 'Concat+Proj Fusion'),
    ('Input-dependent gate', 'Gated Fusion'),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={'width_ratios': [1.25, 1]})

# (a) Mean macro-F1 over three seeds, error bar = standard deviation across seeds
labels, y = [], []
pos = 0.0
single = [('Text only', 'Text-Only', SINGLE_C), ('Speech only (E2V)', 'Speech-Only (E2V)', E2V_C),
          ('Speech only (WavLM)', 'Speech-Only (WavLM)', WAVLM_C)]
for label, setting, c in single:
    m, sd = summary.loc[setting, ['macro_f1_mean', 'macro_f1_std']]
    ax1.barh(-pos, m, height=0.7, color=c, alpha=0.45, xerr=sd,
             error_kw={'ecolor': INK, 'elinewidth': 0.9, 'capsize': 2})
    ax1.text(m + sd + 0.006, -pos, f'{m:.3f}', va='center', fontsize=8.2, color=INK)
    labels.append(label)
    y.append(-pos)
    pos += 1
pos += 0.5
for label, prefix in METHODS:
    for k, (enc, c) in enumerate([('E2V', E2V_C), ('WavLM', WAVLM_C)]):
        m, sd = summary.loc[f'{prefix} ({enc})', ['macro_f1_mean', 'macro_f1_std']]
        yy = -(pos + 0.38 * k)
        ax1.barh(yy, m, height=0.36, color=c, xerr=sd,
                 error_kw={'ecolor': INK, 'elinewidth': 0.9, 'capsize': 2})
        ax1.text(m + sd + 0.006, yy, f'{m:.3f}', va='center', fontsize=8.2, color=INK)
    labels.append(label)
    y.append(-(pos + 0.19))
    pos += 1.1
ax1.set_yticks(y)
ax1.set_yticklabels(labels)
ax1.tick_params(axis='y', length=0)
ax1.set_xlim(0.6, 0.82)
ax1.set_xlabel('Test macro-F1 (mean ± std over 3 seeds; axis starts at 0.6)')
ax1.grid(axis='x', color=GRID, linewidth=0.6)
ax1.set_axisbelow(True)
ax1.spines['left'].set_visible(False)
ax1.set_title('(a) Single modalities and fusion methods', pad=10)
ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=E2V_C), plt.Rectangle((0, 0), 1, 1, color=WAVLM_C)],
           labels=['emotion2vec speech features', 'WavLM speech features'],
           loc='lower center', bbox_to_anchor=(0.45, -0.3), ncol=2, fontsize=8.5)

# (b) Paired differences: input-dependent gate minus concatenation, per fold and seed
pivot = folds.pivot_table(index=['seed', 'test_session'], columns='setting', values='macro_f1')
rng = np.random.RandomState(0)
for k, (enc, c) in enumerate([('E2V', E2V_C), ('WavLM', WAVLM_C)]):
    for j, base in enumerate(['Concat Fusion', 'Concat+Proj Fusion']):
        d = 100 * (pivot[f'Gated Fusion ({enc})'] - pivot[f'{base} ({enc})']).values
        x0 = 2 * k + j
        ax2.scatter(x0 + rng.uniform(-0.12, 0.12, len(d)), d, s=16, color=c, alpha=0.75, linewidths=0)
        ax2.plot([x0 - 0.25, x0 + 0.25], [d.mean()] * 2, color=INK, linewidth=1.6)
        ax2.text(x0, max(d) + 0.5, f'{(d > 0).sum()}/{len(d)}', ha='center', fontsize=8.2, color=INK)
ax2.axhline(0, color=MUTED, linewidth=0.8)
ax2.set_xticks(range(4))
ax2.set_xticklabels(['vs concat\n(E2V)', 'vs concat\n+ proj (E2V)', 'vs concat\n(WavLM)', 'vs concat\n+ proj (WavLM)'],
                    fontsize=8.3)
ax2.set_ylabel('Gate minus baseline (macro-F1 points)')
ax2.grid(axis='y', color=GRID, linewidth=0.6)
ax2.set_axisbelow(True)
ax2.set_title('(b) Input-dependent gate vs. concatenation', pad=10)
lo, hi = ax2.get_ylim()
ax2.set_ylim(lo, hi + 0.8)
ax2.set_xlim(-0.5, 3.5)
ax2.text(0.5, -0.27, 'Dot: one fold and seed. Bar: mean. Number: folds where the gate wins.',
         transform=ax2.transAxes, ha='center', fontsize=8.2, color=MUTED)

fig.tight_layout(w_pad=3)
fig.savefig(os.path.join(ROOT, 'figures', 'results.png'))

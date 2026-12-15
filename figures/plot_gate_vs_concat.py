"""Draw figures/gate_vs_concat.png from results/macro_f1_per_fold.csv (copied from the notebook output).

Usage: python figures/plot_gate_vs_concat.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folds = pd.read_csv(os.path.join(ROOT, 'results', 'macro_f1_per_fold.csv'))

INK, MUTED, GRID = '#1f1f1d', '#6b6a66', '#e6e6e3'
E2V_C, WAVLM_C, SINGLE_C = '#2a78d6', '#eb6834', '#b4b3ae'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'axes.linewidth': 0.8,
    'xtick.color': MUTED, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})


fig, ax2 = plt.subplots(figsize=(6.2, 4.0))

# Paired differences: adaptive gate minus concatenation, per fold and seed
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
ax2.set_xticklabels(['Concatenation', 'Concatenation\n+ projection'] * 2, fontsize=8.3)
for xc, (enc, c) in zip([0.5, 2.5], [('emotion2vec', E2V_C), ('WavLM', WAVLM_C)]):
    ax2.text(xc, -0.2, enc, transform=ax2.get_xaxis_transform(), ha='center', fontsize=9, color=c,
             fontweight='bold')
ax2.set_ylabel('Adaptive gate minus baseline (points)')
ax2.grid(axis='y', color=GRID, linewidth=0.6)
ax2.set_axisbelow(True)
ax2.set_title('Adaptive gate vs. concatenation', pad=10)
lo, hi = ax2.get_ylim()
ax2.set_ylim(lo, hi + 0.8)
ax2.set_xlim(-0.5, 3.5)


fig.tight_layout()
fig.savefig(os.path.join(ROOT, 'figures', 'gate_vs_concat.png'))

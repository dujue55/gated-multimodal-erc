"""Figure 1: macro-F1 of the adaptive gate minus that of the two concatenation methods, per fold and seed.

Usage: python figures/plot_gate_vs_concat.py   (reads results/macro_f1_per_fold.csv)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folds = pd.read_csv(os.path.join(ROOT, 'results', 'macro_f1_per_fold.csv'))
pivot = folds.pivot_table(index=['seed', 'test_session'], columns='setting', values='macro_f1')
style.apply()

fig, ax = plt.subplots(figsize=(6.4, 3.7))
rng = np.random.RandomState(0)
groups = [('E2V', style.E2V_C), ('WavLM', style.WAVLM_C)]
for k, (enc, c) in enumerate(groups):
    for j, base in enumerate(['Concat Fusion', 'Concat+Proj Fusion']):
        d = 100 * (pivot[f'Gated Fusion ({enc})'] - pivot[f'{base} ({enc})']).values
        x0 = 2 * k + j
        ax.scatter(x0 + rng.uniform(-0.13, 0.13, len(d)), d, s=18, color=c, alpha=0.8, linewidths=0)
        ax.plot([x0 - 0.28, x0 + 0.28], [d.mean()] * 2, color=style.INK, linewidth=1.8)
        ax.text(x0, d.max() + 0.45, f'{(d > 0).sum()}/{len(d)}', ha='center', fontsize=9.5, color=style.INK)
ax.axhline(0, color=style.MUTED, linewidth=0.8)
ax.axvline(1.5, color=style.GRID, linewidth=1)
ax.set_xticks(range(4))
ax.set_xticklabels(['Concatenation', 'Concatenation\n+ projection'] * 2, fontsize=9.5)
for xc, (name, c) in zip([0.5, 2.5], [('emotion2vec', style.E2V_C), ('WavLM', style.WAVLM_C)]):
    ax.text(xc, -0.19, name, transform=ax.get_xaxis_transform(), ha='center', color=c, fontweight='bold', va='top')
ax.set_xlim(-0.6, 3.6)
lo, hi = ax.get_ylim()
ax.set_ylim(lo, hi + 0.6)
ax.set_ylabel('Difference in macro-F1 (points)')
ax.grid(axis='y', color=style.GRID, linewidth=0.6)
ax.set_axisbelow(True)
fig.savefig(os.path.join(ROOT, 'figures', 'gate_vs_concat.png'))

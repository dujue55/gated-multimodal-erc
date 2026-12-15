"""Figure 2: F1 per emotion, and per-emotion difference between the adaptive gate and concatenation.

Usage: python figures/plot_per_emotion.py   (reads results/per_class_f1*.csv)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
summary = pd.read_csv(os.path.join(ROOT, 'results', 'per_class_f1.csv'), index_col='setting')
folds = pd.read_csv(os.path.join(ROOT, 'results', 'per_class_f1_per_fold.csv'))
style.apply()
EMOTIONS = ['happy', 'angry', 'sad', 'neutral']
x = np.arange(len(EMOTIONS))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))

# (a) Points with error bars (not bars, because the axis does not start at zero)
series = [('Text only', 'Text-Only', style.TEXT_C, 's', 'none'),
          ('Speech only (emotion2vec)', 'Speech-Only (E2V)', style.E2V_C, 'o', 'none'),
          ('Speech only (WavLM)', 'Speech-Only (WavLM)', style.WAVLM_C, 'o', 'none'),
          ('Adaptive gate (emotion2vec)', 'Gated Fusion (E2V)', style.E2V_C, 'o', 'full'),
          ('Adaptive gate (WavLM)', 'Gated Fusion (WavLM)', style.WAVLM_C, 'o', 'full')]
offsets = np.linspace(-0.28, 0.28, len(series))
for off, (label, setting, c, marker, fill) in zip(offsets, series):
    m = [summary.loc[setting, f'f1_{e}_mean'] for e in EMOTIONS]
    sd = [summary.loc[setting, f'f1_{e}_std'] for e in EMOTIONS]
    ax1.errorbar(x + off, m, yerr=sd, fmt=marker, color=c, ms=6.5, mfc=c if fill == 'full' else 'white',
                 mew=1.4, elinewidth=1, capsize=2, label=label)
ax1.set_xticks(x)
ax1.set_xticklabels([e.capitalize() for e in EMOTIONS])
ax1.set_xlim(-0.5, 3.5)
ax1.set_ylim(0.6, 0.85)
ax1.set_ylabel('Test F1')
ax1.grid(axis='y', color=style.GRID, linewidth=0.6)
ax1.set_axisbelow(True)
ax1.text(-0.12, 1.02, '(a)', transform=ax1.transAxes, fontweight='bold', fontsize=11)
ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, columnspacing=1.2, handletextpad=0.4)

# (b) Adaptive gate minus concatenation, per fold and seed
key = ['seed', 'test_session']
rng = np.random.RandomState(0)
for k, (enc, name, c) in enumerate([('E2V', 'emotion2vec', style.E2V_C), ('WavLM', 'WavLM', style.WAVLM_C)]):
    gate = folds[folds.setting == f'Gated Fusion ({enc})'].set_index(key)
    concat = folds[folds.setting == f'Concat Fusion ({enc})'].set_index(key)
    for j, e in enumerate(EMOTIONS):
        d = 100 * (gate[f'f1_{e}'] - concat[f'f1_{e}']).values
        x0 = j + (k - 0.5) * 0.36
        ax2.scatter(x0 + rng.uniform(-0.07, 0.07, len(d)), d, s=14, color=c, alpha=0.75, linewidths=0,
                    label=name if j == 0 else None)
        ax2.plot([x0 - 0.13, x0 + 0.13], [d.mean()] * 2, color=style.INK, linewidth=1.8)
ax2.axhline(0, color=style.MUTED, linewidth=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels([e.capitalize() for e in EMOTIONS])
ax2.set_ylabel('Difference in F1 (points)')
ax2.grid(axis='y', color=style.GRID, linewidth=0.6)
ax2.set_axisbelow(True)
ax2.text(-0.12, 1.02, '(b)', transform=ax2.transAxes, fontweight='bold', fontsize=11)
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, markerscale=1.5)

fig.tight_layout(w_pad=4)
fig.savefig(os.path.join(ROOT, 'figures', 'per_emotion.png'))

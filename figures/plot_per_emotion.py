"""Draw figures/per_emotion.png from results/per_class_f1.csv and results/per_class_f1_per_fold.csv.

Usage: python figures/plot_per_emotion.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
summary = pd.read_csv(os.path.join(ROOT, 'results', 'per_class_f1.csv'), index_col='setting')
folds = pd.read_csv(os.path.join(ROOT, 'results', 'per_class_f1_per_fold.csv'))

INK, MUTED, GRID = '#1f1f1d', '#6b6a66', '#e6e6e3'
TEXT_C, E2V_C, WAVLM_C = '#8a8984', '#2a78d6', '#eb6834'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'axes.linewidth': 0.8,
    'xtick.color': INK, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})
EMOTIONS = ['happy', 'angry', 'sad', 'neutral']
x = np.arange(len(EMOTIONS))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))

# (a) Per-emotion F1 of the single modalities and of the best fusion
bars = [('Text only', 'Text-Only', TEXT_C, 1.0), ('Speech only (E2V)', 'Speech-Only (E2V)', E2V_C, 0.45),
        ('Speech only (WavLM)', 'Speech-Only (WavLM)', WAVLM_C, 0.45),
        ('Gate (E2V)', 'Gated Fusion (E2V)', E2V_C, 1.0), ('Gate (WavLM)', 'Gated Fusion (WavLM)', WAVLM_C, 1.0)]
w = 0.16
for i, (label, setting, c, alpha) in enumerate(bars):
    m = [summary.loc[setting, f'f1_{e}_mean'] for e in EMOTIONS]
    sd = [summary.loc[setting, f'f1_{e}_std'] for e in EMOTIONS]
    ax1.bar(x + (i - 2) * w, m, width=w * 0.92, color=c, alpha=alpha, label=label, yerr=sd,
            error_kw={'ecolor': INK, 'elinewidth': 0.8, 'capsize': 1.5},
            hatch='' if i < 3 else None, edgecolor='none')
ax1.set_xticks(x)
ax1.set_xticklabels([e.capitalize() for e in EMOTIONS])
ax1.set_ylim(0.55, 0.86)
ax1.set_ylabel('Test F1 (mean ± std over 3 seeds)')
ax1.grid(axis='y', color=GRID, linewidth=0.6)
ax1.set_axisbelow(True)
ax1.set_title('(a) F1 per emotion (axis starts at 0.55)', pad=10)
ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=8.3)

# (b) Gate minus concatenation per emotion, per fold and seed
key = ['seed', 'test_session']
rng = np.random.RandomState(0)
for k, (enc, c) in enumerate([('E2V', E2V_C), ('WavLM', WAVLM_C)]):
    gate = folds[folds.setting == f'Gated Fusion ({enc})'].set_index(key)
    concat = folds[folds.setting == f'Concat Fusion ({enc})'].set_index(key)
    for j, e in enumerate(EMOTIONS):
        diff = 100 * (gate[f'f1_{e}'] - concat[f'f1_{e}']).values
        x0 = j + (k - 0.5) * 0.36
        ax2.scatter(x0 + rng.uniform(-0.07, 0.07, len(diff)), diff, s=12, color=c, alpha=0.7, linewidths=0,
                    label=f'{enc} speech features' if j == 0 else None)
        ax2.plot([x0 - 0.13, x0 + 0.13], [diff.mean()] * 2, color=INK, linewidth=1.6)
ax2.axhline(0, color=MUTED, linewidth=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels([e.capitalize() for e in EMOTIONS])
ax2.set_ylabel('Gate minus concatenation (F1 points)')
ax2.grid(axis='y', color=GRID, linewidth=0.6)
ax2.set_axisbelow(True)
ax2.set_title('(b) Where the gate adds over concatenation', pad=10)
ax2.legend(loc='lower center', bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=8.3, markerscale=1.6)
ax2.text(0.5, -0.42, 'Dot: one fold and seed. Bar: mean.', transform=ax2.transAxes, ha='center',
         fontsize=8.2, color=MUTED)

fig.tight_layout(w_pad=3)
fig.savefig(os.path.join(ROOT, 'figures', 'per_emotion.png'))

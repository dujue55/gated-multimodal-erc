"""Shared figure style: thesis-like, readable at the size shown in the README."""
import matplotlib.pyplot as plt

INK, MUTED, GRID = '#1f1f1d', '#555550', '#e6e6e3'
TEXT_C, E2V_C, WAVLM_C = '#7a7974', '#2a78d6', '#e2602b'


def apply():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10,
        'ytick.labelsize': 10, 'legend.fontsize': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
        'axes.linewidth': 0.8, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
        'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    })

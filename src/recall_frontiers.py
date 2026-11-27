"""Draw the score frontiers of the existing exhaustively evaluated tree models."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from src.any_pair_loss_trial import OUT as ARCHIVE
from src.recall_reference import OUT

YEARS = (2015, 2020, 2025)
PANELS = (
    ('First-time relationships', 'trees_0_seed42', 'first_time', .126, .0086, 2e-5),
    ('Repeated relationships', 'trees_1_seed42', 'repeat', .2, .05085, 1e-3),
)


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, (title, model, task, recall, precision, bottom) in zip(axes, PANELS):
        for year, color in zip(YEARS, ('#526c95', '#a45e25', '#206d54')):
            data = json.loads((ARCHIVE / str(year) / 'test.json').read_text())
            curve = data['curves'][model][task]
            ax.step(np.r_[0., curve['recall']], np.r_[curve['precision'][0], curve['precision']],
                    where='pre', label=str(year), color=color, linewidth=1.4)
        ax.axhline(precision, color='#424242', linestyle='--', linewidth=1, label='Reference precision')
        ax.axvline(recall, color='#777777', linestyle=':', linewidth=1, label=f'{recall:.1%} recall')
        ax.set(title=title, xlabel='Recall', ylabel='Precision (log scale)', xlim=(0, .6),
               yscale='log', ylim=(bottom, 1.))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
        ax.grid(alpha=.18)
        ax.legend(loc='upper right', fontsize=8)
    fig.suptitle('Full-population precision–recall curves for the frozen tree models')
    fig.savefig(OUT / 'reference_frontiers.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    plot()

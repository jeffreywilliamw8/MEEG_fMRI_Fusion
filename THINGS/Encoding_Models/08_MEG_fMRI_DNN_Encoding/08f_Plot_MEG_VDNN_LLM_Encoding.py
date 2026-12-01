"""
Plots the MEG encoding accuracy time courses of the vision DNN (VDNN) and the language
model (LLM), averaged across MEG subjects (output of 08_DNN_Encoding_VDNN_LLM.py with
--modality meg).

For each subject, correlations are first averaged across MEG sensors. The plot shows
the mean across subjects , along with the standard deviation (shaded areas)
and the post-stimulus peak of each layer. No significance
statistics, given the small number of subjects (N=4).
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

parser = argparse.ArgumentParser()
parser.add_argument('--meg_subjects', type=int, nargs='+', default=[1, 2, 3, 4])
parser.add_argument('--results_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/Encoding_Models/results/dnn_encoding/meg')
parser.add_argument('--plots_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/Encoding_Models/plots/dnn_encoding')
args = parser.parse_args()

dnn_types = ['vdnn', 'llm']
dnn_labels = ['VDNN', 'LLM']
dnn_colors = ['#63a1cc', '#fd9f25']


def subject_dir(sub):
    return os.path.join(args.results_dir, f'sub-{sub:02d}', 'vdnn_llm')


def mean_and_std(curves):
    """Mean across subjects, and the mean -/+ one standard deviation across subjects."""
    mean, std = curves.mean(axis=0), curves.std(axis=0)
    return mean, std


times = 1000 * np.load(os.path.join(subject_dir(args.meg_subjects[0]), 'times.npy'))  # ms
post_stimulus = times > 0

fig, ax = plt.subplots(figsize=(10, 6))
print('Peak encoding accuracy (mean across subjects, after image onset):')
for dnn, label, color in zip(dnn_types, dnn_labels, dnn_colors):
    # (Subjects, Times): correlations averaged across channels
    curves = np.array([np.load(os.path.join(subject_dir(sub), f'correlations_dnn-{dnn}.npy')).mean(axis=1)
                       for sub in args.meg_subjects])
    mean,std = mean_and_std(curves)
    peak = np.where(post_stimulus)[0][np.argmax(mean[post_stimulus])]
    print(f'  {label}: r = {mean[peak]:.3f} at {times[peak]:.0f} ms')

    ax.fill_between(times, mean - std, mean + std, color=color, alpha=0.2, lw=0)
    ax.plot(times, mean, color=color, lw=3, label=f'{label}: {times[peak]:.0f} ms')
    ax.scatter(times[peak], mean[peak], color=color, s=120, edgecolors='white', zorder=5)

ax.axvline(0, color='black', lw=2, linestyle='--', alpha=0.5)
ax.axhline(0, color='black', lw=2, alpha=0.2)
ax.set_xlim(times[0], times[-1])
ax.set_xlabel('Time (ms)', fontsize=16)
ax.set_ylabel("Pearson's r", fontsize=16)
ax.set_title(f'MEG encoding accuracy, VDNN & LLM', fontweight='bold', fontsize=16)
ax.legend(frameon=False, fontsize=13)
ax.spines[['top', 'right']].set_visible(False)
ax.spines[['left', 'bottom']].set_linewidth(2.5)
ax.tick_params(axis='both', labelsize=13, width=2.5, length=8)

os.makedirs(args.plots_dir, exist_ok=True)
for ext in ['png', 'svg']:
    save_path = os.path.join(args.plots_dir, f'meg_encoding_vdnn_llm.{ext}')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {save_path}')

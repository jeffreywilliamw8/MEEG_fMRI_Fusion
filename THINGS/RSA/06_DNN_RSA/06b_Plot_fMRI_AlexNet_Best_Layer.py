"""
Surface (flatmap) plot of the best-predicting AlexNet layer per voxel
(output of 06a_DNN_RSA_AlexNet.py with --modality fmri).

Each voxel is coloured by the depth (1 = Conv1 ... 8 = FC8) of the layer whose RDM best
matches the voxel's searchlight RDM (highest Spearman's rho). Voxels whose best top-performing layer is below
0.01 are left transparent. This is to avoid a salt-and-pepper effect across the
flatmap, since the the voxel-wise top-performing layer is a quite noisy measure.
THINGS fMRI volumes are subject-specific, so one flatmap is made per subject.
made per subject.
"""

import argparse
import os

import numpy as np
import cortex
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

parser = argparse.ArgumentParser()
parser.add_argument('--fmri_subjects', type=str, nargs='+', default=['01', '02', '03'])
parser.add_argument('--rho_threshold', type=float, default=0.05,
                    help="Voxels whose best-layer Spearman's rho is below this value are not coloured.")
parser.add_argument('--results_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/RSA/results/dnn_rsa/fmri')
parser.add_argument('--fmri_metadata_dir', type=str,
                    default='/scratch/jeffreykatab/Code/Encoding_Models/THINGS/fMRI/prepared')
parser.add_argument('--pycortex_filestore', type=str,
                    default='/scratch/jeffreykatab/Code/Encoding_Models/THINGS/fMRI/pycortex_filestore')
parser.add_argument('--transform', type=str, default='align_auto')
parser.add_argument('--plots_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/RSA/plots/dnn_rsa')
args = parser.parse_args()

cortex.db.filestore = args.pycortex_filestore
cortex.db.reload_subjects()
subject_map = {'01': 'S1', '02': 'S2', '03': 'S3'}

alexnet_layers = ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'fc6', 'fc7', 'fc8']
layer_labels = ['Conv1', 'Conv2', 'Conv3', 'Conv4', 'Conv5', 'FC6', 'FC7', 'FC8']
layer_colors = ['#0C076E', '#5121A0', '#4C95BA', '#16B28B', '#D4AC0D', '#D17C20', '#B23492', '#CE1414']

# Discrete colormap: one colour per layer depth
layer_cmap = ListedColormap(layer_colors, name='alexnet_layer_depth')
if 'alexnet_layer_depth' not in matplotlib.colormaps:
    matplotlib.colormaps.register(layer_cmap)


def get_volume(values, voxel_coords):
    """Puts voxel values back into the 3D volume; positions outside the brain mask stay NaN (transparent)."""
    shape = (voxel_coords[:, 2].max() + 1, voxel_coords[:, 1].max() + 1, voxel_coords[:, 0].max() + 1)
    vol = np.full(shape, np.nan, dtype=np.float32)
    vol[voxel_coords[:, 2], voxel_coords[:, 1], voxel_coords[:, 0]] = values
    return vol


os.makedirs(args.plots_dir, exist_ok=True)
for sub in args.fmri_subjects:
    metadata = np.load(os.path.join(args.fmri_metadata_dir, f'fmri_{sub}_metadata.npy'), allow_pickle=True).item()
    coords = metadata['fmri']['voxel_coords']

    # (Layers, Voxels)
    results_dir = os.path.join(args.results_dir, f'sub-{sub}', 'alexnet')
    correlations = np.array([np.load(os.path.join(results_dir, f'rho_layer-{layer}.npy'))
                             for layer in alexnet_layers])
    assert correlations.shape[1] == len(coords), \
        f'sub-{sub}: {correlations.shape[1]} voxels in the results but {len(coords)} voxel coordinates.'

    # Top layer for every voxel
    best_layer_depth = (np.argmax(correlations, axis=0) + 1).astype(np.float32)  # 1 ... 8

    # Keep the voxels whose best layer reaches the minimum Spearman's rho
    best_rho = correlations.max(axis=0)
    shown = best_rho >= args.rho_threshold
    best_layer_depth[~shown] = np.nan

    print(f'sub-{sub}: max rho {best_rho.max():.3f}; '
          f'best layer across {shown.sum()} / {len(shown)} voxels with best rho >= {args.rho_threshold}')
    for depth, label in enumerate(layer_labels, start=1):
        print(f'  {label}: {np.sum(best_layer_depth == depth)} voxels')

    # vmin/vmax centred on the integers so that each depth gets exactly one colour
    volume = cortex.Volume(get_volume(best_layer_depth, coords), subject_map[sub], args.transform,
                           vmin=0.5, vmax=8.5, cmap='alexnet_layer_depth')
    fig = cortex.quickflat.make_figure(volume, with_curvature=True, with_rois=True, with_labels=True,
                                       with_colorbar=False, sampler='nearest')
    handles = [Patch(color=c, label=f'{d} - {l}') for d, (l, c) in enumerate(zip(layer_labels, layer_colors), start=1)]
    fig.legend(handles=handles, loc='lower center', ncol=8, frameon=False, fontsize=12,
               title=f'Best-matching AlexNet layer (rho >= {args.rho_threshold})', title_fontsize=13)

    save_path = os.path.join(args.plots_dir, f'fmri_sub-{sub}_alexnet_rsa_best_layer_flatmap.svg')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {save_path}')

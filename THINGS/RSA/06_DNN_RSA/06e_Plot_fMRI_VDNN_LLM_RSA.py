"""
Surface (flatmap) plots of the searchlight RSA scores (Spearman's rho between each voxel's
searchlight RDM and the model RDM, THINGS test set) of the vision DNN (VDNN) and the language model (LLM), output of
06d_DNN_RSA_VDNN_LLM.py with --modality fmri.

One figure per subject (THINGS fMRI volumes are subject-specific), with the VDNN flatmap on
top and the LLM flatmap below. Both models share the same colour scale, so the maps can be
compared directly.
"""

import argparse
import os

import numpy as np
import cortex
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--fmri_subjects', type=str, nargs='+', default=['01', '02', '03'])
parser.add_argument('--vmax', type=float, default=None,
                    help='Upper end of the colour scale. Default: the 99.9th percentile of rho across both models.')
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
dnn_types = ['vdnn', 'llm']
dnn_labels = {'vdnn': 'VDNN (ViT-B/32)', 'llm': 'LLM (all-mpnet-base-v2)'}


def get_volume(values, voxel_coords):
    """Puts voxel values back into the 3D volume; voxels without a value stay NaN (transparent)."""
    shape = (voxel_coords[:, 2].max() + 1, voxel_coords[:, 1].max() + 1, voxel_coords[:, 0].max() + 1)
    vol = np.full(shape, np.nan, dtype=np.float32)
    vol[voxel_coords[:, 2], voxel_coords[:, 1], voxel_coords[:, 0]] = values
    return vol


os.makedirs(args.plots_dir, exist_ok=True)
for sub in args.fmri_subjects:
    metadata = np.load(os.path.join(args.fmri_metadata_dir, f'fmri_{sub}_metadata.npy'), allow_pickle=True).item()
    coords = metadata['fmri']['voxel_coords']

    results_dir = os.path.join(args.results_dir, f'sub-{sub}', 'vdnn_llm')
    correlations = {dnn: np.load(os.path.join(results_dir, f'rho_dnn-{dnn}.npy')) for dnn in dnn_types}
    vmax = args.vmax if args.vmax is not None else np.percentile(np.concatenate(list(correlations.values())), 99.9)

    # VDNN on top, LLM below
    fig, axes = plt.subplots(2, 1, figsize=(12, 13))
    for ax, dnn in zip(axes, dnn_types):
        r = correlations[dnn]
        assert len(r) == len(coords), f'sub-{sub}: {len(r)} voxels in the results but {len(coords)} voxel coordinates.'
        print(f'sub-{sub}, {dnn}: median rho = {np.median(r):.3f}, max rho = {r.max():.3f}')

        volume = cortex.Volume(get_volume(r, coords), subject_map[sub], args.transform,
                               vmin=0.0, vmax=vmax, cmap='viridis')
        cortex.quickflat.make_figure(volume, fig=ax, with_curvature=True, with_rois=True, with_labels=True,
                                     with_colorbar=False)
        ax.set_title(dnn_labels[dnn], fontsize=16, fontweight='bold')

    # One colour bar shared by both flatmaps
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0.0, vmax=vmax))
    fig.colorbar(sm, ax=axes, orientation='horizontal', shrink=0.4, pad=0.03, label="Spearman's rho")
    fig.suptitle(f'sub-{sub}: searchlight RSA', fontsize=18, fontweight='bold')

    save_path = os.path.join(args.plots_dir, f'fmri_sub-{sub}_vdnn_llm_rsa_flatmaps.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {save_path}')

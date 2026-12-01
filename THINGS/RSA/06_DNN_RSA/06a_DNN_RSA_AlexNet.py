"""
RSA of one AlexNet layer with THINGS-fMRI (searchlight, whole brain) or THINGS-MEG
(all time points), on the 100 test images.

The layer's RDM is 1 - Cosine similarity between the test images' features (250 PCs). It is
compared to the neural RDMs with Spearman's rho:
- fMRI: one precomputed searchlight RDM per voxel -> rho per voxel, (n_voxels,)
- MEG:  one precomputed RDM per time point -> rho per time point, (n_time,)

All RDMs are flattened vectors of the 4950 image pairs,
with the images in the same order as the neural test data (fMRI subject 1's
unique test stimuli, shared by all fMRI and MEG subjects).

Parameters
----------
modality : 'fmri' or 'meg'
subject : fMRI subject (1-3) or MEG subject (1-4), depending on modality.
layer : AlexNet layer (conv1 ... fc8).
radius : searchlight radius (mm) of the precomputed fMRI searchlight RDMs.
meg_rdm_metric : which precomputed MEG RDMs to use.
chunk_size : number of fMRI voxels processed at once.
"""

import argparse
import os
import time

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
from tqdm import tqdm

start_time = time.time()

parser = argparse.ArgumentParser()
parser.add_argument('--modality', type=str, default='fmri', choices=['fmri', 'meg'])
parser.add_argument('--subject', type=int, default=1)
parser.add_argument('--layer', type=str, default='conv1',
                    choices=['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'fc6', 'fc7', 'fc8'])
parser.add_argument('--radius', type=float, default=10.0)
parser.add_argument('--meg_rdm_metric', type=str, default='pearsonr',
                    choices=['pearsonr', 'crossnobis', 'decoding_accuracy'])
parser.add_argument('--fmri_rdm_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/RSA/results/searchlight_rdms')
parser.add_argument('--meg_rdm_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data')
parser.add_argument('--meg_times_file', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data/meg_times.npy')
parser.add_argument('--test_stimuli_file', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data/tutorial_notebook/'
                            'meg_test_stimuli.npy')
parser.add_argument('--alexnet_features_file', type=str,
                    default='/scratch/jeffreykatab/Code/Encoding_Models/THINGS/features/visual/alexnet_layerwise/'
                            'alexnet_layerwise_features_250_pcs.npy')
parser.add_argument('--save_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/RSA/results/dnn_rsa')
parser.add_argument('--chunk_size', type=int, default=2000)
args = parser.parse_args()

print('>>> DNN RSA: AlexNet <<<')
for key, val in vars(args).items():
    print('{:22} {}'.format(key, val))

if args.modality == 'fmri' and args.subject not in [1, 2, 3]:
    print(f'No fMRI data for subject {args.subject} (only 1-3). Skipping.')
    raise SystemExit(0)

eps = 1e-8
layer_keys = {'conv1': 'features.2', 'conv2': 'features.5', 'conv3': 'features.7', 'conv4': 'features.9',
              'conv5': 'features.12', 'fc6': 'classifier.2', 'fc7': 'classifier.5', 'fc8': 'classifier.6'}

layers = ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'fc6', 'fc7', 'fc8']


def reindex_features(features, features_stimuli, target_order):
    """Reorder feature rows to match the neural data's stimulus order."""
    stim_to_idx = {stim: i for i, stim in enumerate(features_stimuli)}
    idx = np.array([stim_to_idx[stim] for stim in target_order])
    return features[idx].astype(np.float32)


def centered_ranks(rdms):
    """Ranks of each RDM (row), minus their mean"""
    ranks = rankdata(rdms, axis=-1)
    return ranks - ranks.mean(axis=-1, keepdims=True)


def spearman_rows(neural_rdms, model_ranks):
    """Spearman's rho between each neural RDM (row) and the model RDM."""
    neural_ranks = centered_ranks(neural_rdms)
    rho = (neural_ranks @ model_ranks) / (np.linalg.norm(neural_ranks, axis=1) * np.linalg.norm(model_ranks) + eps)
    return rho.astype(np.float32)


# =============================================================================
# Model RDM of this layer, on the test images in the neural data's order
# =============================================================================
test_stimuli = list(np.load(args.test_stimuli_file, allow_pickle=True))
feat_dict = np.load(args.alexnet_features_file, allow_pickle=True).item()
features = reindex_features(feat_dict['features']['test'][args.layer],
                            list(feat_dict['test_stimuli']), test_stimuli)
del feat_dict

model_rdm = pdist(features, metric='cosine')  # 1 - Cosine similarity, (4950,)
model_ranks = centered_ranks(model_rdm)
print(f'\nAlexNet {args.layer} test features {features.shape} -> RDM {model_rdm.shape}')

# =============================================================================
# Correlate with the neural RDMs
# =============================================================================
if args.modality == 'fmri':
    # (Voxels, Pairs) searchlight RDMs, read from disk chunk by chunk
    fmri_rdms = np.load(os.path.join(args.fmri_rdm_dir, f'sub-{args.subject:02d}',
                                     f'searchlight_rdms_r-{args.radius}.npy'), mmap_mode='r')
    assert fmri_rdms.shape[1] == len(model_rdm), \
        f'Pair count mismatch: fMRI {fmri_rdms.shape[1]}, model {len(model_rdm)}'
    n_voxels = fmri_rdms.shape[0]
    print(f'fMRI searchlight RDMs: {fmri_rdms.shape}')

    rho = np.zeros(n_voxels, dtype=np.float32)
    for start in tqdm(range(0, n_voxels, args.chunk_size), desc='Voxel chunks'):
        end = min(start + args.chunk_size, n_voxels)
        rho[start:end] = spearman_rows(np.asarray(fmri_rdms[start:end]), model_ranks)
    print(f'Spearman rho: median {np.median(rho):.3f}, max {rho.max():.3f}')

else:
    # (Times, Pairs) RDMs of this MEG subject
    meg_rdms = np.load(os.path.join(args.meg_rdm_dir, f'{args.meg_rdm_metric}_rdm_meg_sub-P{args.subject}.npy'))
    assert meg_rdms.shape[1] == len(model_rdm), \
        f'Pair count mismatch: MEG {meg_rdms.shape[1]}, model {len(model_rdm)}'
    times = np.load(args.meg_times_file)[:meg_rdms.shape[0]]
    assert len(times) == meg_rdms.shape[0], 'Fewer MEG time points in meg_times.npy than in the MEG RDMs.'
    print(f'MEG RDMs: {meg_rdms.shape}, {times[0]:.3f} to {times[-1]:.3f} s')

    rho = spearman_rows(meg_rdms, model_ranks)
    print(f'Spearman rho: peak {rho.max():.3f} at {1000 * times[np.argmax(rho)]:.0f} ms')

# =============================================================================
# Save
# =============================================================================
save_dir = os.path.join(args.save_dir, args.modality, f'sub-{args.subject:02d}', 'alexnet')
os.makedirs(save_dir, exist_ok=True)
np.save(os.path.join(save_dir, f'rho_layer-{args.layer}.npy'), rho)
if args.modality == 'meg':
    np.save(os.path.join(save_dir, 'times.npy'), times)
print(f'\nSaved rho {rho.shape} to {save_dir}')
print(f'Done! Total time: {time.time() - start_time:.2f} seconds.')

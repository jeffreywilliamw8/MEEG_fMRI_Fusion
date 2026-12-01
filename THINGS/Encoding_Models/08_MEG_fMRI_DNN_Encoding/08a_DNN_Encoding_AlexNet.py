"""
Encoding analysis of one AlexNet layer, for one fMRI subject (whole brain) or one
MEG subject (all channels and time points), using THINGS-fMRI / THINGS-MEG.

A ridge regression (RidgeCV, one regularization strength per target) predicts the
neural responses from the layer's features (250 PCs) using the training images.
Encoding accuracy is the Pearson correlation between predicted and measured responses
to the test images:
- fMRI: one correlation per voxel -> (n_voxels,)
- MEG:  one regression per time point (targets = channels), one correlation per
        channel and time point -> (n_time, n_channels)

Parameters
----------
modality : 'fmri' or 'meg'
subject : fMRI subject (1-3) or MEG subject (1-4), depending on modality.
layer : AlexNet layer key in the precomputed features dict.
fmri_data_dir : prepared THINGS-fMRI data (fmri_sub-XX.npy dicts with train/test responses and stimulus IDs).
meg_data_dir : prepared THINGS-MEG data (meg_sub-XX_train/test.npy, meg_times.npy, meg_train/test_stimuli.npy).
tmax : last MEG time point (s) to analyze.
chunk_size : number of fMRI voxels fitted at once (to avoid fitting hundreds of thousands of voxels at once).
"""

import argparse
import os
import sys
import time

import numpy as np
from sklearn.linear_model import RidgeCV
from tqdm import tqdm

start_time = time.time()

parser = argparse.ArgumentParser()
parser.add_argument('--modality', type=str, default='fmri', choices=['fmri', 'meg'])
parser.add_argument('--subject', type=int, default=1)
parser.add_argument('--layer', type=str, default='features.2',
                    choices=['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'fc6', 'fc7', 'fc8'])
parser.add_argument('--fmri_data_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data')
parser.add_argument('--meg_data_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data/tutorial_notebook')
parser.add_argument('--alexnet_features_file', type=str,
                    default='/scratch/jeffreykatab/Code/Encoding_Models/THINGS/features/visual/alexnet_layerwise/alexnet_layerwise_features_250_pcs.npy')
parser.add_argument('--save_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/Encoding_Models/results/dnn_encoding')
parser.add_argument('--tmax', type=float, default=0.6)
parser.add_argument('--chunk_size', type=int, default=20000)
args = parser.parse_args()

if args.modality == 'fmri' and args.subject not in [1, 2, 3]:
    print("Invalid fMRI subject. Must be 1, 2, or 3. Exiting.")
    print(f' Execution complete!')
    sys.exit()

print('>>> DNN encoding analysis: AlexNet layer <<<')
for key, val in vars(args).items():
    print('{:22} {}'.format(key, val))

alphas = np.logspace(-6, 10, 20)


def reindex_features(features, features_stimuli, target_order):
    """Reorder feature rows to match the neural data's stimulus order."""
    stim_to_idx = {stim: i for i, stim in enumerate(features_stimuli)}
    idx = np.array([stim_to_idx[stim] for stim in target_order])
    return features[idx].astype(np.float32)


def correlate_columns(predicted, actual):
    """Pearson's r between matching columns of two (Images, Targets) arrays.
    uses np.errstate and np.nan_to_num to avoid NaNs when predictions are constant across a columns (std=0).
    """
    p = predicted - predicted.mean(axis=0)
    a = actual - actual.mean(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (p * a).sum(axis=0) / np.sqrt((p ** 2).sum(axis=0) * (a ** 2).sum(axis=0))
    return np.nan_to_num(r).astype(np.float32)


def fit_and_score(X_train, y_train, X_test, y_test):
    """Ridge regression features -> responses, scored on the test images."""
    model = RidgeCV(alphas=alphas, alpha_per_target=True).fit(X_train, y_train)
    return correlate_columns(model.predict(X_test), y_test)


# =============================================================================
# Neural data and stimulus order
# =============================================================================
if args.modality == 'fmri':
    fmri_dict = np.load(os.path.join(args.fmri_data_dir, f'fmri_sub-{args.subject:02d}.npy'),
                        allow_pickle=True).item()
    neural_train = fmri_dict['fmri_train'].astype(np.float32)   # (8640, n_voxels)
    neural_test = fmri_dict['fmri_test'].astype(np.float32)     # (100, n_voxels)
    train_stimuli = list(fmri_dict['train_stimuli'])
    test_stimuli = list(fmri_dict['test_stimuli'])
    del fmri_dict
else:
    all_times = np.load(os.path.join(args.meg_data_dir, 'meg_times.npy'))
    time_idx = np.where(all_times <= args.tmax)[0]
    times = all_times[time_idx]
    neural_train = np.asarray(np.load(os.path.join(args.meg_data_dir, f'meg_sub-{args.subject:02d}_train.npy'),
                                      mmap_mode='r')[:, :, time_idx], dtype=np.float32)  # (8640, 271 sensors, n_time)
    neural_test = np.asarray(np.load(os.path.join(args.meg_data_dir, f'meg_sub-{args.subject:02d}_test.npy'),
                                     mmap_mode='r')[:, :, time_idx], dtype=np.float32)   # (100, 271 sensors, n_time)
    train_stimuli = list(np.load(os.path.join(args.meg_data_dir, 'meg_train_stimuli.npy'), allow_pickle=True))
    test_stimuli = list(np.load(os.path.join(args.meg_data_dir, 'meg_test_stimuli.npy'), allow_pickle=True))
print(f'{args.modality} sub-{args.subject:02d}: train {neural_train.shape}, test {neural_test.shape}')

# =============================================================================
# AlexNet layer features, aligned to the neural data's stimulus order
# =============================================================================
feat_dict = np.load(args.alexnet_features_file, allow_pickle=True).item()
features_train = reindex_features(feat_dict['features']['train'][args.layer], list(feat_dict['train_stimuli']), train_stimuli)
features_test = reindex_features(feat_dict['features']['test'][args.layer], list(feat_dict['test_stimuli']), test_stimuli)
del feat_dict
print(f'AlexNet {args.layer}: train {features_train.shape}, test {features_test.shape}')

# =============================================================================
# Encoding
# =============================================================================
if args.modality == 'fmri':
    n_voxels = neural_train.shape[1]
    correlations = np.zeros(n_voxels, dtype=np.float32)
    for start in tqdm(range(0, n_voxels, args.chunk_size), desc='Voxel chunks'):
        cols = slice(start, min(start + args.chunk_size, n_voxels))
        correlations[cols] = fit_and_score(features_train, neural_train[:, cols], features_test, neural_test[:, cols])
else:
    n_time = neural_train.shape[2]
    correlations = np.zeros((n_time, neural_train.shape[1]), dtype=np.float32)
    for t in tqdm(range(n_time), desc='Time points'):
        correlations[t] = fit_and_score(features_train, neural_train[:, :, t], features_test, neural_test[:, :, t])

# =============================================================================
# Save
# =============================================================================
save_dir = os.path.join(args.save_dir, args.modality, f'sub-{args.subject:02d}', 'alexnet')
os.makedirs(save_dir, exist_ok=True)
np.save(os.path.join(save_dir, f'correlations_layer-{args.layer}.npy'), correlations)
if args.modality == 'meg':
    np.save(os.path.join(save_dir, 'times.npy'), times)
print(f'Saved correlations {correlations.shape} to {save_dir}')
print(f' Execution complete! Total time: {time.time() - start_time:.2f} seconds.')

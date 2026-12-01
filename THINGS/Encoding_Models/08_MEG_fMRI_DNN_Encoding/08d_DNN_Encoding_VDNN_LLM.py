"""
Encoding analysis of the vision DNN (VDNN, ViT-B/32) or language model (LLM,
all-mpnet-base-v2 caption embeddings) features, for one fMRI subject (whole brain) or one
MEG subject (all channels and time points), using THINGS-fMRI / THINGS-MEG.

A ridge regression (RidgeCV, one regularization strength per target) predicts the
neural responses from the model's features (250 PCs) using the training images.
Encoding accuracy is the Pearson correlation between predicted and measured responses
to the test images:
- fMRI: one correlation per voxel -> (n_voxels,)
- MEG:  one regression per time point (targets = channels), one correlation per
        channel and time point -> (n_time, n_channels)

Parameters
----------
modality : 'fmri' or 'meg'
subject : fMRI subject (1-3) or MEG subject (1-4), depending on modality.
dnn_type : 'vdnn' (ViT-B/32 image features) or 'llm' (sentence embeddings of image descriptions).
fmri_data_dir : prepared THINGS-fMRI data (fmri_sub-XX.npy dicts with train/test responses and stimulus IDs).
meg_data_dir : prepared THINGS-MEG data (meg_sub-XX_train/test.npy, meg_times.npy, meg_train/test_stimuli.npy).
tmax : last MEG time point (s) to analyze.
chunk_size : number of fMRI voxels fitted at once (to avoid fitting hundreds of thousands of voxels at once).
"""

import argparse
import os
import time

import numpy as np
from sklearn.linear_model import RidgeCV
from tqdm import tqdm

start_time = time.time()

parser = argparse.ArgumentParser()
parser.add_argument('--modality', type=str, default='fmri', choices=['fmri', 'meg'])
parser.add_argument('--subject', type=int, default=1)
parser.add_argument('--dnn_type', type=str, default='vdnn', choices=['vdnn', 'llm'])
parser.add_argument('--fmri_data_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data')
parser.add_argument('--meg_data_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data/tutorial_notebook')
parser.add_argument('--vdnn_features_file', type=str,
                    default='/scratch/jeffreykatab/Code/Encoding_Models/THINGS/features/visual/ViT_B_32/'
                            'ViT_B_32_features_768_PCs.npy')
parser.add_argument('--llm_features_file', type=str,
                    default='/scratch/jeffreykatab/Code/Encoding_Models/THINGS/features/language/image_description_embeddings/language_features_all-mpnet-base-v2_florence_moondream.npy')
parser.add_argument('--n_pcs', type=int, default=250)
parser.add_argument('--save_dir', type=str,
                    default='/scratch/jeffreykatab/Projects/fusion/THINGS/Encoding_Models/results/dnn_encoding')
parser.add_argument('--tmax', type=float, default=0.6)
parser.add_argument('--chunk_size', type=int, default=20000)
args = parser.parse_args()

print('>>> DNN encoding analysis: VDNN / LLM <<<')
for key, val in vars(args).items():
    print('{:22} {}'.format(key, val))

alphas = np.logspace(-6, 10, 20)


def reindex_features(features, features_stimuli, target_order):
    """Reorder feature rows to match the neural data's stimulus order."""
    stim_to_idx = {stim: i for i, stim in enumerate(features_stimuli)}
    idx = np.array([stim_to_idx[stim] for stim in target_order])
    return features[idx].astype(np.float32)


def correlate_columns(predicted, actual):
    """Pearson's r between matching columns of two (Images, Targets) arrays."""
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
# VDNN or LLM features (first n_pcs PCs), aligned to the neural data's stimulus order
# =============================================================================
if args.dnn_type == 'vdnn':
    feat_dict = np.load(args.vdnn_features_file, allow_pickle=True).item()
    train_raw, test_raw = feat_dict['train'][:, :args.n_pcs], feat_dict['test'][:, :args.n_pcs]
    train_raw_stimuli = list(feat_dict['train_order_map'].keys())
    test_raw_stimuli = list(feat_dict['test_order_map'].keys())
else:
    feat_dict = np.load(args.llm_features_file, allow_pickle=True).item()
    train_raw, test_raw = feat_dict['pca_train_features'][:, :args.n_pcs], feat_dict['pca_test_features'][:, :args.n_pcs]
    train_raw_stimuli = list(feat_dict['train_stimuli_names'])
    test_raw_stimuli = list(feat_dict['test_stimuli_names'])
del feat_dict
features_train = reindex_features(train_raw, train_raw_stimuli, train_stimuli)
features_test = reindex_features(test_raw, test_raw_stimuli, test_stimuli)
print(f'{args.dnn_type}: train {features_train.shape}, test {features_test.shape}')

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
save_dir = os.path.join(args.save_dir, args.modality, f'sub-{args.subject:02d}', 'vdnn_llm')
os.makedirs(save_dir, exist_ok=True)
np.save(os.path.join(save_dir, f'correlations_dnn-{args.dnn_type}.npy'), correlations)
if args.modality == 'meg':
    np.save(os.path.join(save_dir, 'times.npy'), times)
print(f'Saved correlations {correlations.shape} to {save_dir}')
print(f'Done! Total time: {time.time() - start_time:.2f} seconds.')

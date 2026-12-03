"""
One-time pre-computation of THINGS-fMRI (ROI-selected, no NCSNR filtering) and
THINGS-MEG data into plain .npy files -- every saved file is a bare np array, no
pickled dicts.

fMRI: all voxels of each ROI are saved (no noise-ceiling threshold), together
with their whole-brain voxel indices and their noise ceilings.

MEG: each subject on its own, the subject-average (mean across subjects, same
channels), and the channel-concatenation across subjects.

-----------------------------
Parameters:
- berg_dir: Path to the BERG installation/data directory, used to fetch
  model metadata (stimulus lists, timing) and to locate the raw HDF5 files.
- fmri_subjects: List of THINGS-fMRI subjects to process (1, 2, 3).
- meg_subjects: List of THINGS-MEG subjects (saved individually, averaged,
  and concatenated along the channel axis).
- save_dir: Directory where all .npy files are saved.
- tmax: Upper time bound (seconds post stimulus onset) the MEG data is
  truncated to.
- rois: THINGS ROI names to select fMRI voxels from.
"""
import os
import argparse
import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm
from berg import BERG
import time


start_time = time.time()


# =============================================================================
# Input arguments
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--berg_dir', type=str, default='/scratch/giffordale95/projects/brain-encoding-response-generator')
parser.add_argument('--data_dir', type=str, default='/scratch/jeffreykatab/berg')
parser.add_argument('--fmri_subjects', type=int, nargs='+', default=[1, 2, 3])
parser.add_argument('--meg_subjects', type=int, nargs='+', default=[1, 2, 3, 4])
parser.add_argument('--save_dir', type=str,
                     default='/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data/tutorial_notebook_2')
parser.add_argument('--tmax', type=float, default=1.3)  # seconds post stimulus onset -- a ceiling; downstream code selects its own end time within it
parser.add_argument('--rois', type=str, nargs='+', default=['V1', 'hV4', 'IT'])
parser.add_argument('--voxel_metadata_dir', type=str,
                     default='/scratch/jeffreykatab/Code/Encoding_Models/THINGS/fMRI/betas_csv')  # sub-XX_VoxelMetadata.csv
args = parser.parse_args()

os.makedirs(args.save_dir, exist_ok=True)

print('>>> Pre-computing THINGS-fMRI (ROI, all voxels) and THINGS-MEG data (aligned) <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
    print('{:16} {}'.format(key, val))


berg = BERG(berg_dir=args.berg_dir)


def require_file(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(f" Missing {what}: {path}\n")
    return path


# =============================================================================
# 1. Preparing fMRI data (train + test), per subject, per ROI -- all voxels
# =============================================================================
fmri1_test_stimuli_unique = None
train_stimuli_fmri1 = None

FMRI_TRAIN_DIR = args.berg_dir
FMRI_TEST_DIR = args.data_dir

for fsub in tqdm(args.fmri_subjects, desc='fMRI subjects'):

    metadata_fmri = berg.get_model_metadata(
        'fmri-things_fmri_1-vit_b_32',
        subject=fsub
    )

    fmri_train_file = require_file(os.path.join(FMRI_TRAIN_DIR, 'model_training_datasets',
        'train_dataset-things_fmri_1', f'fmri_sub-{fsub:02d}_split-train.h5'),
        f'fMRI sub-{fsub:02d} train file')
    fmri_train_wb = h5py.File(fmri_train_file, 'r')['neural_data'][:]  # whole brain, all voxels

    fmri_test_file = require_file(os.path.join(FMRI_TEST_DIR, 'model_training_datasets',
        'train_dataset-things_fmri_1', f'fmri_sub-{fsub:02d}_split-test.h5'),
        f'fMRI sub-{fsub:02d} test file')
    fmri_test_all = h5py.File(fmri_test_file, 'r')['neural_data']

    train_stimuli_fmri = metadata_fmri['encoding_model']['train_stimuli']
    test_stimuli_fmri = metadata_fmri['encoding_model']['test_stimuli']
    unique_test_stimuli = np.unique(test_stimuli_fmri)

    if fsub == args.fmri_subjects[0]:
        fmri1_test_stimuli_unique = unique_test_stimuli
        train_stimuli_fmri1 = train_stimuli_fmri

    # Average the fMRI responses across repetitions of the same test stimulus.
    fmri_test_wb = []
    for stim in unique_test_stimuli:
        idx = np.where(test_stimuli_fmri == stim)[0]
        fmri_test_wb.append(fmri_test_all[idx].mean(0))
    fmri_test_wb = np.array(fmri_test_wb)
    np.save(os.path.join(args.save_dir, f'fmri_sub-{fsub:02d}_avg_response_test.npy'), np.mean(fmri_test_wb, axis=0))  # save the average response across all test stimuli for whole-brain plot
    print(f"Saved average response for fMRI sub-{fsub:02d} test stimuli")

    print(f"\n[fMRI sub-{fsub:02d}] whole-brain train {fmri_train_wb.shape}, test {fmri_test_wb.shape}")

    roi_dict = metadata_fmri['roi']
    noise_ceiling_testset = np.asarray(metadata_fmri['encoding_model']['noise_ceiling_testset'])

    # 3D voxel coordinates from the official THINGS voxel metadata. Assumes column j of
    # the BERG whole-brain data is the voxel with voxel_id == j (checked below).
    voxel_meta = pd.read_csv(require_file(
        os.path.join(args.voxel_metadata_dir, f'sub-{fsub:02d}_VoxelMetadata.csv'),
        f'voxel metadata sub-{fsub:02d}')).set_index('voxel_id')
    assert len(voxel_meta) == fmri_train_wb.shape[1], \
        (f"sub-{fsub:02d}: {len(voxel_meta)} voxels in VoxelMetadata vs "
         f"{fmri_train_wb.shape[1]} in the BERG data -- index correspondence cannot be assumed")
    voxel_coords_wb = voxel_meta[['voxel_x', 'voxel_y', 'voxel_z']]

    # Stimulus order is shared by all ROIs for this subject -- save it once.
    np.save(os.path.join(args.save_dir, f'fmri_sub-{fsub:02d}_train_stimuli.npy'), train_stimuli_fmri)
    np.save(os.path.join(args.save_dir, f'fmri_sub-{fsub:02d}_test_stimuli.npy'), unique_test_stimuli)

    for roi in args.rois:
        # Whole-brain voxel indices of this ROI (all voxels, no NCSNR threshold)
        voxel_idx = np.asarray(roi_dict[roi])

        fmri_train_roi = fmri_train_wb[:, voxel_idx]
        fmri_test_roi = fmri_test_wb[:, voxel_idx]

        print(f"[fMRI sub-{fsub:02d}, {roi}] {len(voxel_idx)} voxels -- "
              f"train {fmri_train_roi.shape}, test {fmri_test_roi.shape}")

        np.save(os.path.join(args.save_dir, f'fmri_sub-{fsub:02d}_{roi}_train.npy'), fmri_train_roi)
        np.save(os.path.join(args.save_dir, f'fmri_sub-{fsub:02d}_{roi}_test.npy'), fmri_test_roi)
        # Whole-brain indices of the ROI voxels (for plotting the ROIs on the brain)
        np.save(os.path.join(args.save_dir, f'fmri_sub-{fsub:02d}_{roi}_voxel_idx.npy'), voxel_idx)
        # Noise ceilings of the ROI voxels (to apply an NCSNR threshold later if needed)
        np.save(os.path.join(args.save_dir, f'fmri_sub-{fsub:02d}_{roi}_noise_ceiling.npy'),
                noise_ceiling_testset[voxel_idx])
        # 3D coordinates of the ROI voxels (voxel_x, voxel_y, voxel_z), shape (n_voxels, 3)
        np.save(os.path.join(args.save_dir, f'fmri_sub-{fsub:02d}_{roi}_voxel_coords.npy'),
                voxel_coords_wb.loc[voxel_idx].values)

    del fmri_train_wb, fmri_test_all, fmri_test_wb

# =============================================================================
# 2. MEG: each subject on its own, the subject-average, and the channel-
#    concatenation across subjects. All aligned to fMRI subject 1's stimulus
#    order (train_stimuli_fmri1 / fmri1_test_stimuli_unique) 
# =============================================================================
meg_train, meg_test = None, None              # concatenated across subjects (channel axis)
meg_train_sum, meg_test_sum = None, None      # running sums for the subject-average
meg_times = None

for ms, msub in enumerate(tqdm(args.meg_subjects, desc='MEG subjects')):

    metadata_meg = berg.get_model_metadata(
        'meg-things_meg_1-vit_b_32',
        subject=msub
    )

    # Time point selection (first tmax seconds post stimulus onset)
    times = metadata_meg['meg']['times']
    time_idx = np.where(times <= args.tmax)[0]
    times = times[time_idx]
    if ms == 0:
        meg_times = times

    # Loading the MEG responses
    meg_train_file = require_file(os.path.join(args.data_dir, 'model_training_datasets',
        'train_dataset-things_meg_1', f'meg_P{msub}_all_training_splits.h5'),
        f'MEG P{msub} train file')
    meg_train_sub = h5py.File(meg_train_file, 'r')['neural_data']

    meg_test_file = require_file(os.path.join(args.data_dir, 'model_training_datasets',
        'train_dataset-things_meg_1', f'meg_P{msub}_split-test.h5'),
        f'MEG P{msub} test file')
    meg_test_all = h5py.File(meg_test_file, 'r')['neural_data']
    meg_test_all = meg_test_all[:, :, time_idx].astype(np.float32)

    # Averaging the MEG test responses across repetitions, for the fMRI
    # subject-1 unique test stimuli
    test_stimuli_meg = metadata_meg['encoding_model']['test_stimuli']
    meg_test_sub = []
    for stim in fmri1_test_stimuli_unique:
        idx = [i for i, x in enumerate(test_stimuli_meg) if x == stim]
        meg_test_sub.append(meg_test_all[idx].mean(0))
    meg_test_sub = np.array(meg_test_sub)

    # MEG train
    train_stimuli_meg = metadata_meg['encoding_model']['all_training_splits']['train_stimuli']
    idx_meg = np.array([train_stimuli_meg.index(stim) for stim in train_stimuli_fmri1])
    meg_train_sub = meg_train_sub[:, :, time_idx][idx_meg].astype(np.float32)

    print(f"[MEG P{msub}] train {meg_train_sub.shape}, test {meg_test_sub.shape}")

    # Saving this subject's MEG responses on their own
    np.save(os.path.join(args.save_dir, f'meg_sub-{msub:02d}_train.npy'), meg_train_sub)
    np.save(os.path.join(args.save_dir, f'meg_sub-{msub:02d}_test.npy'), meg_test_sub)

    if ms == 0:
        meg_train, meg_test = meg_train_sub, meg_test_sub
        meg_train_sum = meg_train_sub.astype(np.float64)
        meg_test_sum = meg_test_sub.astype(np.float64)
    else:
        assert meg_train_sub.shape == meg_train_sum.shape, \
            f"MEG P{msub} shape {meg_train_sub.shape} differs from previous subjects {meg_train_sum.shape}"
        # Concatenation across subjects (channel axis)
        meg_train = np.append(meg_train, meg_train_sub, 1)
        meg_test = np.append(meg_test, meg_test_sub, 1)
        # Running sums for the subject-average
        meg_train_sum += meg_train_sub
        meg_test_sum += meg_test_sub

    del meg_train_sub, meg_test_all, meg_test_sub

n_meg = len(args.meg_subjects)
meg_train_avg = (meg_train_sum / n_meg).astype(np.float32)
meg_test_avg = (meg_test_sum / n_meg).astype(np.float32)
del meg_train_sum, meg_test_sum

print(f"\n[MEG, all subjects concatenated] train {meg_train.shape}, test {meg_test.shape}")
print(f"[MEG, averaged across {n_meg} subjects] train {meg_train_avg.shape}, test {meg_test_avg.shape}")

np.save(os.path.join(args.save_dir, 'meg_train.npy'), meg_train)
np.save(os.path.join(args.save_dir, 'meg_test.npy'), meg_test)
np.save(os.path.join(args.save_dir, 'meg_avg_train.npy'), meg_train_avg)
np.save(os.path.join(args.save_dir, 'meg_avg_test.npy'), meg_test_avg)
np.save(os.path.join(args.save_dir, 'meg_times.npy'), meg_times)
# Row order for all MEG files -- fMRI subject 1's order.
np.save(os.path.join(args.save_dir, 'meg_train_stimuli.npy'), train_stimuli_fmri1)
np.save(os.path.join(args.save_dir, 'meg_test_stimuli.npy'), fmri1_test_stimuli_unique)

print(f"Saved MEG arrays to: {args.save_dir}")

print(f"\nExecution complete! Total time: {time.time() - start_time:.2f} seconds.")
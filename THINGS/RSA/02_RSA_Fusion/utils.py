import os
import numpy as np
from sklearn.linear_model import RidgeCV
from threadpoolctl import threadpool_limits
import os
import numpy as np
import h5py

DEFAULT_ALPHAS = np.logspace(-6, 10, 17)
EPS = 1e-8


def load_fmri_wb_data(fmri_subject):
    """
    Load pre-computed whole-brain THINGS-fMRI responses for one subject.

    Returns
    -------
    fmri_train : ndarray, shape (n_train, n_voxels)
    fmri_test : ndarray, shape (n_test, n_voxels)
    """
    data_dir = '/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data'
    fmri_dict = np.load(
        os.path.join(data_dir, f'fmri_sub-{fmri_subject:02d}.npy'),
        allow_pickle=True
    ).item()
    return fmri_dict['fmri_train'], fmri_dict['fmri_test']


def load_fmri_roi_data(fmri_subject, roi, ncsnr_threshold=20.0):
    """
    Load pre-computed THINGS-fMRI responses for one subject, restricted to
    an ROI and further filtered by a noise-ceiling (ncsnr) threshold.


    Returns
    -------
    fmri_train : ndarray, shape (n_train, n_roi_voxels)
        ROI- and ncsnr-filtered fMRI training responses
    fmri_test : ndarray, shape (n_test, n_roi_voxels)
        ROI- and ncsnr-filtered fMRI test responses
    voxel_idx : ndarray, shape (n_roi_voxels,)
        Whole-brain voxel indices of the selected voxels
    """
    data_dir = '/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data'
    fmri_dict = np.load(
        os.path.join(data_dir, f'fmri_sub-{fmri_subject:02d}.npy'),
        allow_pickle=True
    ).item()

    roi_idx = np.asarray(fmri_dict['roi'][roi])
    noise_ceiling_testset = fmri_dict['noise_ceiling_testset']
    roi_noise_ceilings = noise_ceiling_testset[roi_idx]

    # Dual condition: voxel is in the ROI AND passes the ncsnr threshold.

    ncsnr_mask = roi_noise_ceilings >= ncsnr_threshold
    voxel_idx = roi_idx[ncsnr_mask]

    fmri_train = fmri_dict['fmri_train'][:, voxel_idx]
    fmri_test = fmri_dict['fmri_test'][:, voxel_idx]

    return fmri_train, fmri_test, voxel_idx

def load_meg_data(tmax=0.6):
    """
    Load pre-computed whole-brain THINGS-MEG responses (sensors concatenated
    across all MEG subjects)

    Returns
    -------
    meg_train : ndarray, shape (n_train, n_channels, n_time)
    meg_test : ndarray, shape (n_test, n_channels, n_time)
    """
    data_dir = '/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data'
    meg_train_dict = np.load(os.path.join(data_dir, 'meg_train.npy'), allow_pickle=True).item()
    meg_test_dict = np.load(os.path.join(data_dir, 'meg_test.npy'), allow_pickle=True).item()

    times = meg_train_dict['times']
    if tmax > times.max():
        raise ValueError(
            f"Requested tmax={tmax} exceeds the tmax the MEG data was "
            f"pre-computed with ({times.max():.3f}s). Re-run "
            f"THINGS_Precompute_MEG_fMRI_Data.py with a larger --tmax first."
        )
    time_idx = np.where(times <= tmax)[0]

    meg_train = meg_train_dict['meg_train'][:, :, time_idx]
    meg_test = meg_test_dict['meg_test'][:, :, time_idx]

    return meg_train, meg_test


def get_meg_times(data_dir, tmax=0.8):
    """
    Return the MEG time vector (seconds post stimulus onset), truncated to
    tmax
    """
    meg_train_dict = np.load(os.path.join(data_dir, 'meg_train.npy'), allow_pickle=True).item()
    times = meg_train_dict['times']
    if tmax > times.max():
        raise ValueError(
            f"Requested tmax={tmax} exceeds the tmax the MEG data was "
            f"pre-computed with ({times.max():.3f}s). Re-run "
            f"THINGS_Precompute_MEG_fMRI_Data.py with a larger --tmax first."
        )
    np.save(os.path.join(data_dir, 'meg_times.npy'), times[times <= tmax])
    return times[times <= tmax]


def fit_predict_correlate_timepoint(t, meg_train, meg_test, fmri_train, fmri_test_z,
                                     alphas=DEFAULT_ALPHAS, eps=EPS, return_weights=False):
    """
    Fit a RidgeCV MEG-to-fMRI encoding model at one timepoint, predict the
    test fMRI responses, and correlate against the actual test fMRI
    responses. 
    threadpool_limits(1) caps BLAS/OpenMP threads inside this worker so
    joblib's process-level parallelism across timepoints doesn't get
    oversubscribed by numpy/scikit-learn's own internal multithreading.

    Parameters
    ----------
    t : int
        Timepoint index into the time (3rd) axis of meg_train/meg_test.
    meg_train : ndarray, shape (n_train, n_channels, n_time)
    meg_test : ndarray, shape (n_test, n_channels, n_time)
    fmri_train : ndarray, shape (n_train, n_voxels)
        Raw-units training targets (whole-brain or ROI-restricted).
    fmri_test_z : ndarray, shape (n_test, n_voxels)
        Centered/normalized test targets, precomputed once outside the
        per-timepoint loop (same fmri_test_z reused at every timepoint).
    alphas : array-like
        Ridge regularization strengths RidgeCV chooses from.
    eps : float
        Numerical-stability constant for standard deviations.
    return_weights : bool, default False
        If True, also return the fitted RidgeCV weights (coef_, intercept_)
        for this timepoint.

    Returns
    -------
    corr_t : ndarray, shape (n_voxels,)
        Per-voxel correlation between predicted and actual test fMRI
        responses at this timepoint.
    coef_t : ndarray, shape (n_voxels, n_channels), only if return_weights
        RidgeCV regression weights for this timepoint.
    intercept_t : ndarray, shape (n_voxels,), only if return_weights
        RidgeCV intercepts for this timepoint.
    """
    with threadpool_limits(limits=1):
        meg2fmri = RidgeCV(alphas=alphas, alpha_per_target=True)
        meg2fmri.fit(meg_train[:, :, t], fmri_train)

        # Predict via explicit matrix multiplication instead of .predict()
        t_fmri = meg_test[:, :, t] @ meg2fmri.coef_.T + meg2fmri.intercept_

        # Center/normalize, then correlate via the elementwise z-scored
        # product-and-mean trick (== diag(A.T @ B) / n_test
        t_fmri_z = (t_fmri - t_fmri.mean(0)) / (t_fmri.std(0) + eps)
        corr_t = (t_fmri_z * fmri_test_z).mean(axis=0)

    if return_weights:
        return corr_t, meg2fmri.coef_, meg2fmri.intercept_
    return corr_t


 
 
def load_meg_test_trials(berg, berg_dir, meg_subject, canonical_test_stimuli, tmax=0.6):
    """
    Returns (data, times). data shape: (n_stim, n_reps, n_chan, n_time), stimulus order
    matching canonical_test_stimuli, repetitions kept raw (not averaged).
    """
    metadata_meg = berg.get_model_metadata('meg-things_meg_1-vit_b_32', subject=meg_subject)
    times = metadata_meg['meg']['times']
    time_idx = np.where(times <= tmax)[0]
    times = times[time_idx]
 
    meg_test_file = os.path.join(berg_dir, 'model_training_datasets',
        'train_dataset-things_meg_1', f'meg_P{meg_subject}_split-test.h5')
    meg_test_all = h5py.File(meg_test_file, 'r')['neural_data']
    meg_test_all = meg_test_all[:, :, time_idx].astype(np.float32)
 
    test_stimuli_meg = metadata_meg['encoding_model']['test_stimuli']
    data = []
    for stim in canonical_test_stimuli:
        idx = [i for i, x in enumerate(test_stimuli_meg) if x == stim]
        data.append(meg_test_all[idx])
    return np.stack(data, axis=0), times
 


 
def get_roi_voxel_idx(data_dir, fmri_subject, roi, ncsnr_threshold=20.0):
    """Whole-brain voxel indices of an ROI's voxels passing the noise-ceiling threshold."""
    d = np.load(os.path.join(data_dir, f'fmri_sub-{fmri_subject:02d}.npy'),
                allow_pickle=True).item()
    roi_idx = np.asarray(d['roi'][roi])
    ncsnr = d['noise_ceiling_testset'][roi_idx]
    del d
    return roi_idx[ncsnr >= ncsnr_threshold]
 
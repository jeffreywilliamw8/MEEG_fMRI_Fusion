"""
Extracts language features from the THINGS image captions (3 Florence-2-large +
2 Moondream2 captions per image) using sentence-transformers/all-mpnet-base-v2.

Each caption is embedded, embeddings are averaged across an image's captions
(3-5 per image), z-scored with training-set statistics, and reduced with PCA
fitted on the training images only.

The train/test split is taken from the prepared fMRI stimulus lists (not from
the order of the caption file), so the split is guaranteed to match the
MEG/fMRI data. Downstream scripts re-order rows by stimulus name anyway.
"""

import os
import json
import time
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

start_time = time.time()

# --- Configuration ---
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
JSON_PATH = "/home/jeffreykatab/Projects/fusion/THINGS/Encoding_Models/results/image_descriptions_florence_moondream.json"
FMRI_DICT_PATH = "/scratch/jeffreykatab/Projects/fusion/THINGS/prepared_data/fmri_sub-01.npy"  # train/test stimulus lists
SAVE_DIR = "/scratch/jeffreykatab/Code/Encoding_Models/THINGS/features/language/image_description_embeddings"
SAVE_NAME = "language_features_all-mpnet-base-v2_florence_moondream.npy" 
os.makedirs(SAVE_DIR, exist_ok=True)

N_PCS = 250
BATCH_SIZE = 64
SEED = 8

# =============================================================================
# 1. Load captions and the train/test split
# =============================================================================
print("Loading captions...")
with open(JSON_PATH, 'r') as f:
    captions = json.load(f)

fmri_dict = np.load(FMRI_DICT_PATH, allow_pickle=True).item()
train_stims = list(fmri_dict['train_stimuli'])   # 8640
test_stims = list(fmri_dict['test_stimuli'])     # 100
del fmri_dict

missing = [s for s in train_stims + test_stims if s not in captions]
assert not missing, f"{len(missing)} stimuli have no captions, e.g. {missing[:5]}"
print(f"Train stimuli: {len(train_stims)}, test stimuli: {len(test_stims)}")

# =============================================================================
# 2. Encode all captions in one batched pass
# =============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Initializing {MODEL_NAME} on {device}...")
model = SentenceTransformer(MODEL_NAME, device=device)

all_stims = train_stims + test_stims
flat_captions, owners = [], []
for i, stim in enumerate(all_stims):
    flat_captions.extend(captions[stim])
    owners.extend([i] * len(captions[stim]))
owners = np.array(owners)

print(f"Encoding {len(flat_captions)} captions...")
flat_embeddings = model.encode(flat_captions, batch_size=BATCH_SIZE,
                               show_progress_bar=True, convert_to_numpy=True)

# =============================================================================
# 3. Average embeddings per image (3-5 captions each)
# =============================================================================
n_captions = np.bincount(owners, minlength=len(all_stims))
embeddings = np.zeros((len(all_stims), flat_embeddings.shape[1]), dtype=np.float64)
np.add.at(embeddings, owners, flat_embeddings)
embeddings /= n_captions[:, None]
print(f"Captions per image: min {n_captions.min()}, max {n_captions.max()}, "
      f"mean {n_captions.mean():.2f}")

X_train_raw = embeddings[:len(train_stims)]
X_test_raw = embeddings[len(train_stims):]

# =============================================================================
# 4. Z-score and PCA (both fitted on the training images only)
# =============================================================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

pca = PCA(n_components=N_PCS, random_state=SEED)
X_train_pca = pca.fit_transform(X_train).astype(np.float32)
X_test_pca = pca.transform(X_test).astype(np.float32)
print(f"PCA: {N_PCS} components explain {pca.explained_variance_ratio_.sum() * 100:.1f}% "
      f"of the training variance")

# =============================================================================
# 5. Save (same keys as the previous language feature file)
# =============================================================================
save_file = os.path.join(SAVE_DIR, SAVE_NAME)
np.save(save_file, {
    'train_features': X_train.astype(np.float32),        # z-scored, 768-dim
    'test_features': X_test.astype(np.float32),
    'pca_train_features': X_train_pca,                    # z-scored + PCA, N_PCS-dim
    'pca_test_features': X_test_pca,
    'train_stimuli_names': train_stims,
    'test_stimuli_names': test_stims,
    'n_captions_per_image': dict(zip(all_stims, n_captions.tolist())),
})

print(f"\nSaved to: {save_file}. Time: {time.time() - start_time:.2f} seconds.")
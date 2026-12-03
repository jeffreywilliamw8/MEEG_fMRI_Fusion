"""
Generates 5 COCO-style captions per THINGS image:
    - 3 captions from Florence-2-large (native transformers port, '<CAPTION>' task)
    - 2 captions from Moondream2 (pinned revision, short-caption mode)

All captions for an image are saved together as one list in a single JSON file:
    {"dog_12s.jpg": [florence_1, florence_2, florence_3, moondream_1, moondream_2], ...}
(Florence captions first, Moondream captions last.)

Distinct captions are obtained by sampling. A caption is rejected if it is a
near-duplicate of any caption already accepted for that image (across both
models), if it looks like a product/web listing (®, ™, ©), or if it is empty.
Accepted captions are normalized (capitalized, ending with a period).
If a model cannot produce enough distinct captions within MAX_ROUNDS, the image
keeps fewer captions and a warning is printed.
"""

import os
import re
import json
import time
import random
import traceback
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM, Florence2ForConditionalGeneration

start_time = time.time()

# --- Reproducibility ---
SEED = 8
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# --- Configuration & Paths ---
IMAGE_DIR = "/scratch/jeffreykatab/Code/Encoding_Models/THINGS/Images_and_Metadata/object_images"
METADATA_PATH = "/scratch/jeffreykatab/Code/Encoding_Models/THINGS/fMRI/betas_csv/sub-01_StimulusMetadata.csv"
SAVE_PATH = "/home/jeffreykatab/Projects/fusion/THINGS/Encoding_Models/results/image_descriptions_florence_moondream.json"
CHECKPOINT_INTERVAL = 100
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

FLORENCE_ID = "florence-community/Florence-2-large"   # native port of microsoft/Florence-2-large
MOONDREAM_ID = "vikhyatk/moondream2"
MOONDREAM_REVISION = "2025-06-21"                     # pinned: the remote code changes between revisions

N_FLORENCE = 3
N_MOONDREAM = 2
TEMPERATURE = 1.0
TOP_P = 0.9
MAX_NEW_TOKENS = 40
MAX_ROUNDS = 10                 # sampling rounds per model to reach its quota of distinct captions
SIMILARITY_THRESHOLD = 0.6      # content-word Jaccard above which a caption counts as a near-duplicate
MAX_CONSECUTIVE_ERRORS = 10

device = "cuda" if torch.cuda.is_available() else "cpu"

# =============================================================================
# 1) Load the models
# =============================================================================
print(f"[Loading] {FLORENCE_ID}...")
florence_dtype = torch.float16 if device == "cuda" else torch.float32
florence = Florence2ForConditionalGeneration.from_pretrained(FLORENCE_ID, dtype=florence_dtype).to(device).eval()
florence_processor = AutoProcessor.from_pretrained(FLORENCE_ID)

print(f"[Loading] {MOONDREAM_ID} (revision {MOONDREAM_REVISION})...")
moondream = AutoModelForCausalLM.from_pretrained(
    MOONDREAM_ID,
    revision=MOONDREAM_REVISION,
    trust_remote_code=True,
    dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    device_map={"": device},
).eval()

# =============================================================================
# 2) Caption cleaning and near-duplicate filtering
# =============================================================================
_LISTING_RE = re.compile(r"[®™©]")
_STOPWORDS = {"a", "an", "the", "of", "on", "in", "with", "and", "is", "are", "to",
              "at", "its", "it", "next", "top", "some", "there", "that", "this"}


def normalize_caption(text):
    """Keep the first sentence, collapse whitespace, capitalize, end with a period."""
    text = " ".join(text.strip().split())
    text = re.split(r"(?<=[.!?])\s+", text)[0]          # first sentence only
    text = text.strip(" \"'")
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text += "."
    return text


def content_words(text):
    words = re.findall(r"[a-z]+", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def is_near_duplicate(candidate, accepted):
    cand = content_words(candidate)
    for other in accepted:
        ref = content_words(other)
        union = cand | ref
        if union and len(cand & ref) / len(union) > SIMILARITY_THRESHOLD:
            return True
    return False


def try_accept(raw_caption, accepted):
    """Returns the normalized caption if it passes all filters, else None."""
    if _LISTING_RE.search(raw_caption):
        return None
    caption = normalize_caption(raw_caption)
    if len(content_words(caption)) < 2:
        return None
    if is_near_duplicate(caption, accepted):
        return None
    return caption

# =============================================================================
# 3) Caption generation per model
# =============================================================================
def florence_samples(image, n):
    """One generate() call returning n sampled Florence-2 captions."""
    inputs = florence_processor(text="<CAPTION>", images=image, return_tensors="pt").to(device, florence_dtype)
    with torch.inference_mode():
        generated_ids = florence.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            num_beams=1,
            num_return_sequences=n,
        )
    return florence_processor.batch_decode(generated_ids, skip_special_tokens=True)


def moondream_sample(image):
    """One sampled Moondream2 short caption."""
    # 'variant' must be present: this Moondream revision reads settings["variant"] directly
    settings = {"temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_NEW_TOKENS,
                "variant": None}
    with torch.inference_mode():
        return moondream.caption(image, length="short", settings=settings)["caption"]


def get_captions(image_path):
    image = Image.open(image_path).convert("RGB")
    accepted = []

    # Florence-2: up to N_FLORENCE distinct captions
    n_florence = 0
    for _ in range(MAX_ROUNDS):
        for raw in florence_samples(image, N_FLORENCE + 2):
            caption = try_accept(raw, accepted)
            if caption:
                accepted.append(caption)
                n_florence += 1
            if n_florence == N_FLORENCE:
                break
        if n_florence == N_FLORENCE:
            break

    # Moondream2: up to N_MOONDREAM distinct captions (also distinct from Florence's)
    n_moondream = 0
    for _ in range(MAX_ROUNDS):
        caption = try_accept(moondream_sample(image), accepted)
        if caption:
            accepted.append(caption)
            n_moondream += 1
        if n_moondream == N_MOONDREAM:
            break

    if n_florence < N_FLORENCE or n_moondream < N_MOONDREAM:
        print(f"\nWarning: {os.path.basename(image_path)} has {n_florence} Florence and "
              f"{n_moondream} Moondream captions")
    return accepted

# =============================================================================
# 4) Processing loop with checkpointing and resume support
# =============================================================================
df = pd.read_csv(METADATA_PATH)
all_stimuli = df.drop_duplicates(subset=['stimulus'])  # 8740 unique THINGS images

if os.path.exists(SAVE_PATH):
    with open(SAVE_PATH, "r") as f:
        descriptions = json.load(f)
    print(f"[Resuming] Loaded {len(descriptions)} already-captioned images from {SAVE_PATH}")
else:
    descriptions = {}

print(f"[Generating] {N_FLORENCE} Florence-2 + {N_MOONDREAM} Moondream2 captions per image...")

n_processed_this_run = 0
n_consecutive_errors = 0
for _, row_data in tqdm(all_stimuli.iterrows(), total=len(all_stimuli)):
    filename = row_data['stimulus']
    if filename in descriptions:
        continue  # already captioned in a previous run

    path = os.path.join(IMAGE_DIR, row_data['concept'], filename)
    try:
        descriptions[filename] = get_captions(path)
        n_consecutive_errors = 0
    except Exception as e:
        n_consecutive_errors += 1
        print(f"\nError on {filename}: {e}")
        traceback.print_exc()
        if n_processed_this_run == 0 or n_consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            raise  # fail fast: first image, or a run of failures

    n_processed_this_run += 1
    if n_processed_this_run % CHECKPOINT_INTERVAL == 0:
        with open(SAVE_PATH, "w") as f:
            json.dump(descriptions, f, indent=4)
        print(f"\n[Checkpoint] Saved at {len(descriptions)} total images captioned.")

# Final save
with open(SAVE_PATH, "w") as f:
    json.dump(descriptions, f, indent=4)

print(f"\n[Done] {len(descriptions)} images captioned. File saved to {SAVE_PATH}")
print(f"Execution complete! Total time: {time.time() - start_time:.2f} seconds.")
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from torch.utils.data import DataLoader
from transformers import BlipForConditionalGeneration, BlipProcessor

from config import BLIP_NAME, IGNORE_WORDS, LABELS, RESULTS
from data import ShortcutDataset
from embed import pil_list

MIN_COUNT = 5
FILLER = {"sitting", "standing", "there", "arafed", "araffe", "image", "picture", "photo", "close"}
CAPTIONS = f"{RESULTS}captions_val.csv"


@torch.no_grad()
def make_captions(ds):
    processor = BlipProcessor.from_pretrained(BLIP_NAME)
    model = BlipForConditionalGeneration.from_pretrained(BLIP_NAME).cuda().eval()
    captions = []

    for images in DataLoader(ds, batch_size=32, num_workers=4, collate_fn=pil_list):
        out = model.generate(**processor(images=images, return_tensors="pt").to("cuda"), max_new_tokens=30)
        captions += processor.batch_decode(out, skip_special_tokens=True)
        print(f"captioned {len(captions)}/{len(ds)}")
        
    return captions


if __name__ == "__main__":
    ds = ShortcutDataset("val")

    if not os.path.exists(CAPTIONS):
        pd.DataFrame({"caption": make_captions(ds)}).to_csv(CAPTIONS, index=False)

    captions = pd.read_csv(CAPTIONS)["caption"]

    skip = ENGLISH_STOP_WORDS | FILLER | set(IGNORE_WORDS)
    words = [{w for w in re.findall(r"[a-z]+", c.lower()) if len(w) > 2 and w not in skip} for c in captions]
    counts = pd.Series([w for ws in words for w in ws]).value_counts()
    keywords = counts[counts >= MIN_COUNT].index.tolist()

    print(f"{len(keywords)} keywords")

    # fraction of each cluster's captions containing each word, Suspect minus Base
    suspect = np.load(f"{RESULTS}suspect_val.npy")
    has_word = np.array([[k in ws for k in keywords] for ws in words])

    for c, name in enumerate(LABELS):
        s, b = has_word[(ds.y == c) & suspect].mean(0), has_word[(ds.y == c) & ~suspect].mean(0)

        print(f"\n{name}: word, Suspect %, Base %")

        for j in np.argsort(-(s - b))[:10]:
            print(f"  {keywords[j]:12s} {s[j]:4.0%} {b[j]:4.0%}")

import numpy as np
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import CLIPModel, CLIPProcessor

from config import CLIP_NAME, EMBEDDINGS, IGNORE_WORDS, LABELS, RESULTS
from data import ShortcutDataset

TOP = 8

if __name__ == "__main__":
    ds = ShortcutDataset("val")
    suspect = np.load(f"{RESULTS}suspect_val.npy")
    img = np.load(f"{EMBEDDINGS}clip_val.npy")
    vectors = []

    for label in range(len(LABELS)):
        vector = img[(ds.y == label) & suspect].mean(0) - img[(ds.y == label) & ~suspect].mean(0)
        vectors.append(vector / np.linalg.norm(vector))

    processor = CLIPProcessor.from_pretrained(CLIP_NAME)
    skip = ENGLISH_STOP_WORDS | set(IGNORE_WORDS)

    words = sorted(t[:-4] for t in processor.tokenizer.get_vocab() if t.endswith("</w>"))
    words = [w for w in words if w.isalpha() and len(w) > 2 and w not in skip]

    model = CLIPModel.from_pretrained(CLIP_NAME).cuda().eval()
    text = []

    with torch.no_grad():
        for i in range(0, len(words), 512):
            inputs = processor(text=[f"a photo of {w}" for w in words[i:i + 512]], return_tensors="pt", padding=True).to("cuda")
            e = model.get_text_features(**inputs).pooler_output
            text.append((e / e.norm(dim=1, keepdim=True)).cpu())

    text = torch.cat(text).numpy()

    for label, vector in enumerate(vectors):
        print(f"{LABELS[label]}: {', '.join(words[j] for j in np.argsort(-(text @ vector))[:TOP])}")

    print(f"cosine between the two Shortcut Vectors: {vectors[0] @ vectors[1]:.2f}")

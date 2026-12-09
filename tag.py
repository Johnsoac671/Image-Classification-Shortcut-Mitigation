import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from config import CLIP_NAME, EMBEDDINGS, LABELS, PHRASES, PROMPT, RESULTS
from data import ShortcutDataset


def median_split(score, y):
    tag = np.zeros(len(y), dtype=int)

    for c in range(len(LABELS)):
        tag[y == c] = score[y == c] > np.median(score[y == c])

    return tag


@torch.no_grad()
def clip_tags(img, y, model, processor, phrase_lists):
    score = np.zeros(len(y))

    for c, label in enumerate(LABELS):
        vectors = []

        for phrases in phrase_lists:
            inputs = processor(text=[PROMPT.format(label=label, phrase=p) for p in phrases], return_tensors="pt", padding=True).to("cuda")

            e = model.get_text_features(**inputs).pooler_output
            e = (e / e.norm(dim=1, keepdim=True)).mean(0)

            vectors.append((e / e.norm()).cpu().numpy())

        score[y == c] = img[y == c] @ (vectors[1] - vectors[0])

    return median_split(score, y)


if __name__ == "__main__":
    model, processor = CLIPModel.from_pretrained(CLIP_NAME).cuda().eval(), CLIPProcessor.from_pretrained(CLIP_NAME)
    
    for split in ["val", "test"]:
        ds = ShortcutDataset(split)
        tag = clip_tags(np.load(f"{EMBEDDINGS}clip_{split}.npy"), ds.y, model, processor, PHRASES)

        np.save(f"{RESULTS}tag_{split}.npy", tag)

        correct = tag == ds.shortcut

        print(f"{split}: tag accuracy={correct.mean():.3f}  " + "  ".join(f"{n}={correct[ds.group == g].mean():.2f}" for g, n in enumerate(ds.group_names)))

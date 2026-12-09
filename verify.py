import numpy as np
from transformers import CLIPModel, CLIPProcessor

from config import CLIP_NAME, CONTROLS, EMBEDDINGS, LABELS, MODELS, PHRASES
from data import ShortcutDataset
from tag import clip_tags, median_split


def report(name, half, ds, correct):
    print(f"\n{name}")

    for c, label in enumerate(LABELS):
        m = ds.y == c
        a, b = correct[m & (half == 0)].mean(), correct[m & (half == 1)].mean()

        print(f"  {label:10s} A={a:.3f}  B={b:.3f}  gap={abs(a - b):.2f}")


if __name__ == "__main__":
    ds = ShortcutDataset("test")
    correct = np.load(f"{MODELS}preds_test.npy") == ds.y
    img = np.load(f"{EMBEDDINGS}clip_test.npy")
    model, processor = CLIPModel.from_pretrained(CLIP_NAME).cuda().eval(), CLIPProcessor.from_pretrained(CLIP_NAME)

    report("discovered attribute", clip_tags(img, ds.y, model, processor, PHRASES), ds, correct)

    for name, phrases in CONTROLS.items():
        report(f"{name} (control)", clip_tags(img, ds.y, model, processor, phrases), ds, correct)
        
    rand = np.random.default_rng(0).random(len(ds))
    report("random halves (control)", median_split(rand, ds.y), ds, correct)
    report("actual labels", ds.shortcut, ds, correct)

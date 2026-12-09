import os

import numpy as np
from sklearn.cluster import KMeans

from config import EMBEDDINGS, LABELS, MODELS, RESULTS
from data import ShortcutDataset

if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    train_ds, val_ds = ShortcutDataset("train"), ShortcutDataset("val")
    wrong = np.load(f"{MODELS}preds_val.npy") != val_ds.y

    minority = np.zeros(len(val_ds), dtype=bool)
    for label in range(len(LABELS)):
        common = np.bincount(train_ds.shortcut[train_ds.y == label]).argmax()
        minority |= (val_ds.y == label) & (val_ds.shortcut != common)

    for space in ["resnet", "clip"]:
        embedding = np.load(f"{EMBEDDINGS}{space}_val.npy")
        embedding = embedding / np.linalg.norm(embedding, axis=1, keepdims=True)
        suspect = np.zeros(len(val_ds), dtype=bool)

        print(f"\n[{space}]")

        for label, name in enumerate(LABELS):
            index = np.where(val_ds.y == label)[0]

            clusters = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(embedding[index])
            worst = max([0, 1], key=lambda k: wrong[index][clusters == k].mean())

            suspect[index[clusters == worst]] = True
            s = suspect[index]

            print(f"  {name}: error={wrong[index][s].mean():.3f}  precision={minority[index][s].mean():.2f}  "f"recall={s[minority[index]].mean():.2f}  (share of class errors: {s[wrong[index]].mean():.2f})")
        
        print(f"  overall precision={minority[suspect].mean():.3f}")

        if space == "resnet":
            np.save(f"{RESULTS}suspect_val.npy", suspect)

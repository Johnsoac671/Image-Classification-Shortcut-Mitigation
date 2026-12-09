# AI GENERATED SCRIPT
# for displaying images in grid

import matplotlib.pyplot as plt
import numpy as np

from config import LABELS, MODELS, RESULTS
from data import ShortcutDataset

ROWS = 8
COLS = 5

if __name__ == "__main__":
    ds = ShortcutDataset("val")
    wrong = np.load(f"{MODELS}preds_val.npy") != ds.y
    suspect = np.load(f"{RESULTS}suspect_val.npy")
    rng = np.random.default_rng(0)
    n = ROWS * COLS

    for c, name in enumerate(LABELS):
        fig = plt.figure(figsize=(2 * COLS * 1.3, ROWS * 1.3 + 1), layout="constrained")
        fig.suptitle(f"{name}: Suspect vs Base Cluster (red = misclassified)", fontsize=14)
        for sub, title, in_cluster in zip(fig.subfigures(1, 2, wspace=0.03), ["Suspect", "Base"], [suspect, ~suspect]):
            members = np.where((ds.y == c) & in_cluster)[0]
            errs, rights = members[wrong[members]], members[~wrong[members]]
            errs = rng.choice(errs, min(n // 2, len(errs)), replace=False)  # errors first, up to half
            shown = np.concatenate([errs, rng.choice(rights, min(n - len(errs), len(rights)), replace=False)])
            sub.suptitle(f"{title}: {len(members)} images, {wrong[members].mean():.0%} wrong")
            for ax, i in zip(sub.subplots(ROWS, COLS).flat, list(shown) + [None] * n):
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(i is not None and wrong[i])
                    spine.set_edgecolor("red"); spine.set_linewidth(3)
                if i is not None:
                    ax.imshow(ds[i][0].resize((128, 128)))
        fig.savefig(f"{RESULTS}clusters_{name}.png", dpi=100)
        plt.close(fig)
        print("saved", f"{RESULTS}clusters_{name}.png")

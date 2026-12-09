import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import EMBEDDINGS, MODELS, RESULTS, SHORTCUT_VALUES
from data import ShortcutDataset, group_accuracy

RUNS = 10


def dfr(name, groups, val_x, val_y, test_x, test_ds):
    results = []

    for seed in range(RUNS):
        rng = np.random.default_rng(seed)
        n = np.bincount(groups).min() 
        
        index = np.concatenate([rng.choice(np.where(groups == group)[0], n, replace=False) for group in np.unique(groups)])

        classifier = LogisticRegression(max_iter=2000).fit(val_x[index], val_y[index])
        results.append(group_accuracy(classifier.predict(test_x), test_ds)[:2])

    avg, worst = np.mean(results, 0)
    print(f"{name:20s} avg={avg:.3f}  worst={worst:.3f}")


if __name__ == "__main__":
    val_ds, test_ds = ShortcutDataset("val"), ShortcutDataset("test")
    scaler = StandardScaler().fit(np.load(f"{EMBEDDINGS}resnet_val.npy"))
    val_x = scaler.transform(np.load(f"{EMBEDDINGS}resnet_val.npy"))
    test_x = scaler.transform(np.load(f"{EMBEDDINGS}resnet_test.npy"))

    avg, worst, _ = group_accuracy(np.load(f"{MODELS}preds_test.npy"), test_ds)

    print(f"{'no mitigation':20s} avg={avg:.3f}  worst={worst:.3f}")

    tag_groups = val_ds.y * len(SHORTCUT_VALUES) + np.load(f"{RESULTS}tag_val.npy")

    dfr("derived shortcut", tag_groups, val_x, val_ds.y, test_x, test_ds)
    dfr("actual shortcut", val_ds.group, val_x, val_ds.y, test_x, test_ds)

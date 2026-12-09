import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from wilds import get_dataset

from config import DATASET, LABELS, SHORTCUT, SHORTCUT_VALUES

normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
train_transform = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
test_transform = transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(), normalize])


class ShortcutDataset(Dataset):

    def __init__(self, split, transform=None):
        wilds_ds = get_dataset(dataset=DATASET, download=True, root_dir="data/")
        self.subset = wilds_ds.get_subset(split, transform=transform)
        
        self.y = self.subset.y_array.numpy()
        self.shortcut = self.subset.metadata_array[:, wilds_ds.metadata_fields.index(SHORTCUT)].numpy()

        self.group = self.y * len(SHORTCUT_VALUES) + self.shortcut
        self.group_names = [f"{l}/{s}" for l in LABELS for s in SHORTCUT_VALUES]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x, _, _ = self.subset[i]
        return x, int(self.y[i]), int(self.group[i]), i


def group_accuracy(pred, ds):
    correct = pred == ds.y
    groups = [correct[ds.group == g].mean() for g in range(len(ds.group_names))]
    return correct.mean(), min(groups), groups


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        ds = ShortcutDataset(split)
        print(split, dict(zip(ds.group_names, np.bincount(ds.group).tolist())))

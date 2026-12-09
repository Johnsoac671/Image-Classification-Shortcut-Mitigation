import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from config import BATCH_SIZE, EPOCHS, LABELS, LR, MODELS, PATIENCE, WEIGHT_DECAY
from data import ShortcutDataset, group_accuracy, test_transform, train_transform


@torch.no_grad()
def predict(model, ds, name):
    model.eval()

    preds = torch.cat([model(x.cuda()).argmax(1).cpu() for x, _, _, _ in DataLoader(ds, batch_size=128, num_workers=4)]).numpy()
    avg, worst, groups = group_accuracy(preds, ds)

    print(f"{name}: avg={avg:.3f} worst={worst:.3f}  " + "  ".join(f"{n}={a:.3f}" for n, a in zip(ds.group_names, groups)))
    return preds


if __name__ == "__main__":
    os.makedirs(MODELS, exist_ok=True)
    train_ds = ShortcutDataset("train", train_transform)
    val_ds = ShortcutDataset("val", test_transform)
    test_ds = ShortcutDataset("test", test_transform)

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(2048, len(LABELS))
    model.cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.CrossEntropyLoss()
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    best_acc, best_epoch = 0.0, 0
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0

        for x, y, _, _ in loader:
            loss = loss_fn(model(x.cuda()), y.cuda())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)

        print(f"epoch {epoch}: loss={total / len(train_ds):.4f}")

        val_acc = (predict(model, val_ds, "val") == val_ds.y).mean()

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), f"{MODELS}model_best.pt")

        elif epoch - best_epoch >= PATIENCE:

            print(f"no improvement for {PATIENCE} epochs, stopping")
            break

    print(f"best val acc {best_acc:.3f} at epoch {best_epoch}")
    model.load_state_dict(torch.load(f"{MODELS}model_best.pt"))
    np.save(f"{MODELS}preds_val.npy", predict(model, val_ds, "val"))
    np.save(f"{MODELS}preds_test.npy", predict(model, test_ds, "test"))

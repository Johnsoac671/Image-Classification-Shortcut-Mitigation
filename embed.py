import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet50
from transformers import CLIPModel, CLIPProcessor

from config import CLIP_NAME, EMBEDDINGS, LABELS, MODELS
from data import ShortcutDataset, test_transform


def pil_list(batch):
    return [x for x, _, _, _ in batch]


if __name__ == "__main__":
    os.makedirs(EMBEDDINGS, exist_ok=True)

    with torch.no_grad():
        model = resnet50()
        model.fc = torch.nn.Linear(2048, len(LABELS))
        model.load_state_dict(torch.load(f"{MODELS}model_best.pt"))

        model.fc = torch.nn.Identity()
        model.cuda().eval()

        for split in ["train", "val", "test"]:
            loader = DataLoader(ShortcutDataset(split, test_transform), batch_size=128, num_workers=4)
            embed = torch.cat([model(x.cuda()).cpu() for x, _, _, _ in loader]).numpy()
            np.save(f"{EMBEDDINGS}resnet_{split}.npy", embed)

            print(split, "resnet", embed.shape)

        clip = CLIPModel.from_pretrained(CLIP_NAME).cuda().eval()
        processor = CLIPProcessor.from_pretrained(CLIP_NAME)

        for split in ["val", "test"]:
            out = []

            for images in DataLoader(ShortcutDataset(split), batch_size=64, num_workers=4, collate_fn=pil_list):
                pixels = processor(images=images, return_tensors="pt")["pixel_values"].cuda()
                e = clip.get_image_features(pixel_values=pixels).pooler_output
                out.append((e / e.norm(dim=1, keepdim=True)).cpu())

            embed = torch.cat(out).numpy()
            np.save(f"{EMBEDDINGS}clip_{split}.npy", embed)
            
            print(split, "clip", embed.shape)

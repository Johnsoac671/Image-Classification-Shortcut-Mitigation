# Image-Classification-Shortcut-Mitigation

Finds and fixes a classifier's shortcut without shortcut labels. The pipeline trains a ResNet-50, clusters each class's features to find a Suspect Cluster, names it with BLIP captions and CLIP words, tags every image with CLIP and retrains the last layer with DFR. It is set up for [Waterbirds](https://github.com/kohpangwei/group_DRO).

## Setup
This project was done locally with an AMD GPU, meaning all packages were downloaded for ROCm instead of CUDA. There shouldnt be any issues, but there are occasionally differences.
Python 3.12 with a GPU build of PyTorch + torchvision, then:

```
pip install wilds scikit-learn pandas matplotlib transformers
```

The dataset downloads itself into `data/` the first time a script runs.

## Running

Run each script from the repo root, in this order. Outputs go to `models/`, `embeddings/` and `results/`, in a subfolder named after the dataset.

| Step | Script | What it does | Output |
|---|---|---|---|
| 0 | `python data.py` | Prints image counts per group (sanity check) | - |
| 1 | `python train.py` | Fine-tunes ResNet-50, early stopping on val accuracy | `model_best.pt`, `preds_val/test.npy` |
| 2 | `python embed.py` | ResNet features (all splits) + CLIP image embeddings (val/test) | `resnet_*.npy`, `clip_*.npy` |
| 3 | `python cluster.py` | KMeans (k=2) per class on val; flags the high-error Suspect Cluster | `suspect_val.npy` |
| 4 | `python show_clusters.py` | (optional) Image grids of Suspect vs Base Cluster | `clusters_<class>.png` |
| 5 | `python caption.py` | BLIP captions for val; words over-represented in the Suspect Cluster | `captions_val.csv` |
| 6 | `python geometry.py` | CLIP words closest to the Shortcut Vector (Suspect mean - Base mean) | printed |
| 7 | edit `config.py` | Write `PHRASES` from what steps 5-6 printed | - |
| 8 | `python tag.py` | Tags each val/test image with the shortcut via CLIP prompts | `tag_val/test.npy` |
| 9 | `python verify.py` | Accuracy gap between tag halves vs. control attributes | printed |
| 10 | `python mitigate.py` | DFR on val with our tags vs. true groups, scored on test | printed |

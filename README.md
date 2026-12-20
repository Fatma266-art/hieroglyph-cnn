# 𓂀 Egyptian Hieroglyph Recognition with CNNs

Classifying a single Egyptian hieroglyph image into its **Gardiner code** (e.g. `D21`, `G17`, `N35`), then mapping the code to its Arabic letter and sign type.

**Dataset:** [HamdiJr/Egyptian_hieroglyphs](https://huggingface.co/datasets/HamdiJr/Egyptian_hieroglyphs) (Hugging Face)

---

## Project Pipeline

```
Hieroglyph image (grayscale, 50x75)
        ↓
      Best CNN
        ↓
Gardiner code + confidence   (e.g. D21)
        ↓
Code → Arabic lookup table
        ↓
Arabic letter + sign type  (+ Grad-CAM visualization)
```

---

## Shared Setup (agreed by everyone)

| Item | Value |
|---|---|
| Classes | 25 most frequent classes, listed in `classes.json` |
| Split | Stratified 70 / 15 / 15, fixed in `splits.json` |
| Samples | train 1940 · val 416 · test 416 |
| Random seed | `42` |
| Image size | `64x64` for from-scratch models, `224x224` for pretrained |
| Augmentation | Light rotation (±10°), small shift and zoom, **no horizontal flip** |
| Git workflow | One branch per person, Pull Request into `main` |

> Do **not** re-run `prepare.py`. It was run once to generate `classes.json` and `splits.json`. Everyone must use the same files.

---

## Getting Started

```bash
git clone https://github.com/Fatma266-art/hieroglyph-cnn.git
cd hieroglyph-cnn
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
```

### Load the data

```python
from src.data import *

set_seed()

# From-scratch models (1 channel, 64x64)
loaders, classes = get_loaders(batch_size=32, size=64)

# Pretrained models (3 channels, 224x224)
loaders, classes = get_loaders(batch_size=32, size=224, pretrained=True)
```

`loaders` is a dict with `train`, `val` and `test` DataLoaders.

### Train and evaluate

```python
from src.utils import train, evaluate

history = train(model, loaders, epochs=30, lr=1e-4, save_path="model.pth")
print(evaluate(model, loaders["test"])["acc"])
```

`train()` saves the checkpoint with the best **validation** accuracy. `evaluate()` returns `loss`, `acc`, `preds` and `trues`.

### Reproduce the VGG16 result

```bash
python train_vgg16.py    # trains and saves vgg16.pth
python eval_vgg16.py     # loads the best checkpoint and reports test accuracy
```

---

## Repository Structure

```
hieroglyph-cnn/
├── src/
│   ├── data.py            # data loading, transforms, loaders
│   ├── utils.py           # shared train() and evaluate()
│   └── models/
│       └── vgg16.py       # VGG16 from scratch
├── classes.json           # the 25 selected Gardiner codes
├── splits.json            # fixed train/val/test indices
├── prepare.py             # one-time generation of the two files above
├── train_vgg16.py
├── eval_vgg16.py
└── requirements.txt
```

> `*.pth` checkpoints are git-ignored. Share them through Google Drive when needed (for example, Grad-CAM needs the best model).

---

## Results

| Model | Test Accuracy | Owner |
|---|---|---|
| VGG16 (from scratch, BatchNorm) | **97.6%** | Person 1 |
| 3-block CNN baseline | – | Person 2 |
| ResNet50 | – | Person 2 |
| DenseNet121 | – | Person 3 |
| Inception v3 (transfer learning) | – | Person 3 |

**Note:** the dataset is imbalanced (from 403 images for `N35` down to 30 for `N37`), so besides accuracy, please also report precision, recall, F1 and the confusion matrix.

---

## Team Tasks

| Person | Responsibilities |
|---|---|
| **1** | Data pipeline, shared `train()`/`evaluate()`, VGG16 from scratch |
| **2** | 3-block CNN baseline and improved version, feature maps, ResNet50, metrics code |
| **3** | DenseNet121, Inception v3 transfer learning (feature extraction + fine-tuning), Optuna, final comparison table |
| **4** | Gardiner → Arabic table, Grad-CAM on the best model, demo |

**Optional:** word-level NLP using `bbaw_egyptian` (sequence of codes → transliteration/meaning). Taken by whoever finishes first.
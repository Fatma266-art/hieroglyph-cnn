# 𓂀 Egyptian Hieroglyph Recognition with CNNs

An Egyptian hieroglyph recognition system that classifies a single hieroglyph image into its **Gardiner code** (e.g. `D21`, `G17`, `N35`), then provides its Arabic equivalent, sign type, transliteration, and meaning.

The project also includes **Grad-CAM visualization** to explain CNN predictions and an interactive **Gradio demo**.

**Dataset:** [HamdiJr/Egyptian_hieroglyphs](https://huggingface.co/datasets/HamdiJr/Egyptian_hieroglyphs) (Hugging Face)

---

## Project Pipeline

```text
Hieroglyph image (grayscale, 64x64)
        ↓
      Best CNN
        ↓
Gardiner code + confidence (e.g. D21)
        ↓
Gardiner → Arabic lookup table
        ↓
Arabic equivalent + sign type + transliteration + meaning
        ↓
Grad-CAM heatmap and visualization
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

`loaders` is a dictionary containing `train`, `val`, and `test` DataLoaders.

### Train and evaluate

```python
from src.utils import train, evaluate

history = train(model, loaders, epochs=30, lr=1e-4, save_path="model.pth")
print(evaluate(model, loaders["test"])["acc"])
```

- `train()` saves the checkpoint with the best validation accuracy.
- `evaluate()` returns `loss`, `acc`, `preds`, and `trues`.

### Reproduce the VGG16 result

```bash
python train_vgg16.py
python eval_vgg16.py
```

---

## Hieroglyph Interpretation & Visualization

### 1. Gardiner Code Lookup

The lookup table maps the 25 selected Gardiner codes to their corresponding information.

The table is stored in `gardiner_table.csv` and includes:

- Gardiner code
- Transliteration
- Arabic equivalent
- Sign type
- Meaning and additional notes

### 2. Grad-CAM Visualization

Grad-CAM is applied to the best-performing CNN model to visualize the image regions that contribute to its prediction.

It generates:
- A heatmap highlighting important image regions.
- An overlay combining the heatmap with the original hieroglyph image.

### 3. Interactive Demo

The project includes a Gradio interface for testing the complete recognition pipeline.

Run the demo:

```bash
python demo.py
```

Upload a hieroglyph image to view:
- Predicted Gardiner code.
- Prediction confidence.
- Arabic equivalent and sign information.
- Grad-CAM visualization.

---

## Repository Structure

```text
hieroglyph-cnn/
├── src/
│   ├── data.py
│   ├── utils.py
│   └── models/
│       └── vgg16.py
│
├── classes.json
├── splits.json
├── gardiner_table.csv
│
├── prepare.py
├── train_vgg16.py
├── eval_vgg16.py
│
├── gradcam.py
├── demo.py
│
└── requirements.txt
```

> Model checkpoints (`*.pth`) are git-ignored. Share the best checkpoint separately when needed to run the demo or Grad-CAM.

---

## Results

| Model | Test Accuracy | Owner |
|---|---|---|
| VGG16 (from scratch, BatchNorm) | **97.6%** | Person 1 |
| 3-block CNN baseline | – | Person 2 |
| ResNet50 | – | Person 2 |
| DenseNet121 | – | Person 3 |
| Inception v3 (transfer learning) | – | Person 3 |

**Evaluation Note:** The dataset is imbalanced (from 403 images for `N35` down to 30 for `N37`). Therefore, in addition to accuracy, models should be evaluated using precision, recall, F1-score, and a confusion matrix.

---

## Team Tasks

| Person | Responsibilities |
|---|---|
| **1** | Data pipeline, shared `train()` / `evaluate()`, VGG16 from scratch |
| **2** | 3-block CNN baseline and improved version, feature maps, ResNet50, metrics code |
| **3** | DenseNet121, Inception v3 transfer learning (feature extraction + fine-tuning), Optuna, final comparison table |
| **4** | Gardiner → Arabic lookup table, Grad-CAM on the best model, interactive Gradio demo |

---

## Optional Future Work

**Word-level NLP using the `bbaw_egyptian` dataset**

- Input: A sequence of Gardiner codes.
- Output: Corresponding transliteration and meaning.

This is an optional extension and is not part of the completed CNN recognition pipeline.
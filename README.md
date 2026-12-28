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
python -m src.train_vgg16
python -m src.eval_vgg16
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
python src/Shaimaa/demo.py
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
│   ├── __init__.py        # makes `src.*` imports find each member folder
│   ├── Fatma/             # data, train/evaluate, VGG16
│   ├── Malak/             # CNNs, ResNet50, metrics, notebook
│   ├── Hend/              # DenseNet121, Inception v3, Optuna, comparison
│   ├── Shaimaa/           # Gardiner table, Grad-CAM, demo
│   └── nlp/               # translation and multi-sign demo
├── classes.json
├── splits.json
└── requirements.txt
```

Run all commands from the project root. Set `PYTHONPATH` first (PowerShell: `$env:PYTHONPATH="."`).

> Model checkpoints (`*.pth`) are git-ignored. Put `vgg16.pth` in the project root.

---

## Results

| Model | Test Accuracy | Owner |
|---|---|---|
| VGG16 (from scratch, BatchNorm) | **97.6%** | Person 1 |
| 3-block CNN baseline | 95.9% | Person 2 |
| Improved 3-block CNN | 97.4% | Person 2 |
| ResNet50 | **98.1%** (ImageNet pretrained) | Person 2 |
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

## NLP: Translating Sign Sequences

```text
Sign images → VGG16 → Gardiner codes → hiero-transformer → English → NLLB-200 → Arabic
```

- [hiero-transformer](https://huggingface.co/mattiadc/hiero-transformer) (De Cao et al. 2024, CC BY-SA 4.0): pretrained M2M100 model for Ancient Egyptian. We did not train it.
- [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) (CC BY-NC 4.0, non-commercial): English to Arabic.

```bash
python -m src.nlp.translate --setup     # once
python -m src.nlp.translate "D21 N35"
python -m src.nlp.app                   # web demo
```

**Limitations:** images are limited to the 25 classes (typed codes are not). Signs must be given one per image, in reading order. Translations are approximate. The setup score is not a fair test score, because the pretrained model was likely trained on the same corpus.

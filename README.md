# 𓂀 Egyptian Hieroglyph Recognition with CNNs and NLP

This project classifies hieroglyph images into their **Gardiner codes** (e.g. `D21`, `G17`, `N35`), shows the sign's information with a **Grad-CAM** explanation, and translates sign sequences into English and Arabic.

**Dataset:** [HamdiJr/Egyptian_hieroglyphs](https://huggingface.co/datasets/HamdiJr/Egyptian_hieroglyphs) (Hugging Face)

---

## Pipeline

```text
Single sign                          Sign sequence
-----------                          -------------
Image (grayscale, 64x64)             One or more images
        ↓                                    ↓
      VGG16                          Split into signs, then VGG16
        ↓                                    ↓
Gardiner code + confidence           Gardiner codes (e.g. I10 D46 I9)
        ↓                                    ↓
Lookup table + Grad-CAM              hiero-transformer → English
                                             ↓
                                     NLLB-200 → Arabic
```

---

## Shared Setup

| Item | Value |
|---|---|
| Classes | 25 most frequent classes, listed in `classes.json` |
| Split | Stratified 70 / 15 / 15, fixed in `splits.json` |
| Samples | train 1940 · val 416 · test 416 |
| Random seed | `42` |
| Image size | `64x64` from scratch, `224x224` pretrained, `299x299` Inception v3 |
| Augmentation | Rotation (±10°), small shift and zoom, **no horizontal flip** |

> Do **not** re-run `prepare.py`. Everyone must use the same `classes.json` and `splits.json`.

---

## Getting Started

```powershell
git clone https://github.com/Fatma266-art/hieroglyph-cnn.git
cd hieroglyph-cnn
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="."
```

Run all commands from the project root, and set `PYTHONPATH` in every new terminal.

The demos need `vgg16.pth` in the project root. Other checkpoints (`*.pth`) are git-ignored.

---

## Usage

### Single-sign demo

```powershell
python src/Shaimaa/demo.py
```

Upload one sign to see the predicted code, confidence, transliteration, Arabic equivalent, sign type, meaning and Grad-CAM heatmap.

### Translation demo

```powershell
python make_test_images.py        # single signs and words from the test split
python make_sentence_images.py    # several signs in one image
python -m src.nlp.app
```

Upload either several separate images (read in file-name order) or one image with signs side by side, separated by wide white gaps. The codes can be corrected by hand before translating.

The translation models are downloaded on first use (several GB). `nlp_config.json` is included, so `--setup` does not need to be run again.

### Evaluate and train VGG16

```powershell
python -m src.eval_vgg16     # test accuracy of vgg16.pth
python -m src.train_vgg16    # retrain (overwrites vgg16.pth)
```

---

## Results

| Model | Test Accuracy | Owner |
|---|---|---|
| 3-block CNN baseline | 95.9% | Person 2 |
| Improved 3-block CNN | 97.4% | Person 2 |
| VGG16 (from scratch, BatchNorm) | **97.6%** | Person 1 |
| ResNet50 (ImageNet pretrained) | **98.1%** | Person 2 |
| DenseNet121 | – | Person 3 |
| Inception v3 (transfer learning) | – | Person 3 |

ResNet50 scores slightly higher than VGG16. VGG16 is used in the demos because the difference is small (about two test images) and it works on small 64x64 images.

The dataset is imbalanced (403 images for `N35`, 30 for `N37`), so precision, recall, F1-score and a confusion matrix should be read together with accuracy.

---

## NLP Models

- [hiero-transformer](https://huggingface.co/mattiadc/hiero-transformer) (De Cao et al. 2024, CC BY-SA 4.0): pretrained M2M100 model for Ancient Egyptian.
- [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) (CC BY-NC 4.0, non-commercial): English to Arabic.

We did not train either model.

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
├── make_test_images.py
├── make_sentence_images.py
├── nlp_config.json
├── classes.json
├── splits.json
└── requirements.txt
```

---

## Team Tasks

| Person | Responsibilities |
|---|---|
| **1** | Data pipeline, shared `train()` / `evaluate()`, VGG16 |
| **2** | Baseline and improved CNN, feature maps, ResNet50, metrics |
| **3** | DenseNet121, Inception v3, Optuna, model comparison |
| **4** | Gardiner lookup table, Grad-CAM, Gradio demo |

---

## Limitations

- Image recognition covers only the 25 classes.
- Sign splitting does not work on photos of real inscriptions or on stacked signs.
- The test words and sentences are composed by us; the sign images come from the test split.
- Translation quality is low, and outputs should not be treated as reliable.
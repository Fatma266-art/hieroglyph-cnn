import json, random
from collections import Counter
import numpy as np
import torch
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import os

SEED = 42
TOP_K = 25                 # عدد الـ classes (20-30)
IMG_COL, LABEL_COL = "image", "label"   # اتأكدي من الأسماء الحقيقية

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_label_from_path(img):
    """الـ label = اسم الفولدر اللي فيه الصورة (كود Gardiner)."""
    return os.path.basename(os.path.dirname(img.filename))


def load_raw():
    ds = load_dataset("HamdiJr/Egyptian_hieroglyphs")
    ds = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    print(ds)            # شوفي الأعمدة هنا
    print(ds.features)
    return ds

def get_labels(ds):
    cache = getattr(ds, "_labels_cache", None)
    if cache is None:
        cache = [get_label_from_path(ds[i][IMG_COL]) for i in range(len(ds))]
        ds._labels_cache = cache
    return cache

def build_splits(ds, top_k=TOP_K, seed=SEED):
    """يستبعد UNKNOWN، ياخد أكتر top_k classes، ويعمل stratified split 70/15/15."""
    labels = get_labels(ds)
    counts = Counter(l for l in labels if str(l).upper() != "UNKNOWN")
    classes = [c for c, _ in counts.most_common(top_k)]
    keep = [i for i, l in enumerate(labels) if l in classes]
    y = [labels[i] for i in keep]

    tr, tmp, y_tr, y_tmp = train_test_split(
        keep, y, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(
        tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    json.dump(classes, open("classes.json", "w"), ensure_ascii=False, indent=2)
    json.dump({"train": tr, "val": va, "test": te}, open("splits.json", "w"))
    print({k: len(v) for k, v in {"train": tr, "val": va, "test": te}.items()})
    print("counts per class:", {c: counts[c] for c in classes})
    return classes, {"train": tr, "val": va, "test": te}

class HieroDataset(Dataset):
    def __init__(self, ds, indices, classes, transform):
        self.ds, self.idx, self.transform = ds, indices, transform
        self.c2i = {c: i for i, c in enumerate(classes)}
        labels = get_labels(ds)
        self.labels = [self.c2i[labels[i]] for i in indices]

    def __len__(self): return len(self.idx)

    def __getitem__(self, k):
        img = self.ds[self.idx[k]][IMG_COL].convert("L")
        return self.transform(img), self.labels[k]

def get_transforms(size=64, pretrained=False):
    ch = 3 if pretrained else 1
    base = [T.Grayscale(num_output_channels=ch), T.Resize((size, size))]
    norm = T.Normalize([0.5]*ch, [0.5]*ch)
    train_tf = T.Compose(base + [
        T.RandomRotation(10),
        T.RandomAffine(0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.ToTensor(), norm])                      # بدون flip
    eval_tf = T.Compose(base + [T.ToTensor(), norm])
    return train_tf, eval_tf

def get_loaders(batch_size=32, size=64, pretrained=False):
    ds = load_raw()
    classes = json.load(open("classes.json"))
    splits = json.load(open("splits.json"))
    train_tf, eval_tf = get_transforms(size, pretrained)
    out = {}
    for name, tf in [("train", train_tf), ("val", eval_tf), ("test", eval_tf)]:
        d = HieroDataset(ds, splits[name], classes, tf)
        out[name] = DataLoader(d, batch_size=batch_size, shuffle=(name == "train"))
    return out, classes

from pathlib import Path
from src.data import get_loaders

loaders, classes = get_loaders()
test = loaders["test"].dataset

def save(code, path):
    k = test.labels.index(classes.index(code))
    path.parent.mkdir(parents=True, exist_ok=True)
    test.ds[test.idx[k]]["image"].save(path)

# photos for frist GUI
for code in classes:
    save(code, Path("test_images") / f"{code}.png")

# photos for second GUI
words = {"rn": ["D21", "N35"], "pn": ["Q3", "N35"], "kt": ["V31", "X1"]}
for word, codes in words.items():
    for i, code in enumerate(codes, 1):
        save(code, Path("test_words") / word / f"{i}.png")
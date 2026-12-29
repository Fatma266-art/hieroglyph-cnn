from pathlib import Path
from PIL import Image

words = {
    "rn": ["D21", "N35"],
    "pn": ["Q3", "N35"],
    "kt": ["V31", "X1"],
    "1": ["I10", "D46", "I9"],
    "2": ["I10", "D46", "N35", "I9"],
    "3": ["D21", "N35", "V31"],
    "4": ["I10", "D46", "I9", "D21", "N35", "V31"],
    "5": ["D21", "N35", "I9"],
    "6": ["M17", "N35", "V31"],
    "7": ["M17", "G17", "I9"],
    "8": ["D4", "D21", "I9"],
    "9": ["E34", "N35", "N35", "I9"],
    "10": ["I10", "D46", "I9", "N35", "V31"],
    "11": ["M17", "G43", "I9", "G17", "Q3", "X1"],
    "12": ["M17", "N35", "V31", "R8"],
    "13": ["M17", "N35", "V31", "S29", "N35", "V31"],
    "14": ["D21", "N35", "V31", "G17", "D21", "Z1", "M17"],
    "15": ["D35", "D21", "N35", "I9"],
    "16": ["I10", "D46", "M17", "N35", "V31"],
}
Path("test_sentences").mkdir(exist_ok=True)

for name, codes in words.items():
    tiles = [Image.open(f"test_images/{c}.png").convert("L") for c in codes]
    width = sum(t.width for t in tiles) + 40 * (len(tiles) + 1)
    canvas = Image.new("L", (width, max(t.height for t in tiles) + 20), 255)
    x = 40
    for t in tiles:
        canvas.paste(t, (x, 10))
        x += t.width + 40
    canvas.save(f"test_sentences/{name}.png")
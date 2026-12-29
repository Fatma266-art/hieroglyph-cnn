"""Images -> VGG16 -> Gardiner codes -> meaning.  Run: python -m src.nlp.app"""
import json
import re
from pathlib import Path
import numpy as np
import gradio as gr
import torch
from PIL import Image

from src.data import get_transforms
from src.models.vgg16 import VGG16
from src.nlp.translate import translate

classes = json.loads(Path("classes.json").read_text(encoding="utf-8"))
model = VGG16(len(classes))
model.load_state_dict(torch.load("vgg16.pth", map_location="cpu"))
model.eval()
_, eval_tf = get_transforms(64)


def natural(path):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", Path(path).name)]


def split_signs(img, gap=20):
    """Cut one image into signs at wide white gaps, left to right."""
    a = np.array(img.convert("L"))
    blank = "".join("1" if c else "0" for c in (a >= 250).all(axis=0))
    cuts = [0] + [x for m in re.finditer("1{%d,}" % gap, blank) for x in m.span()] + [a.shape[1]]
    signs = []
    for left, right in zip(cuts[::2], cuts[1::2]):
        rows = np.where((a[:, left:right] < 250).any(axis=1))[0]
        if right - left > 4 and len(rows):
            signs.append(img.crop((left, int(rows[0]), right, int(rows[-1]) + 1)))
    return signs


def recognize(files):
    codes = []
    for f in sorted(files or [], key=natural):
        for sign in split_signs(Image.open(f).convert("L")):
            x = eval_tf(sign).unsqueeze(0)
            with torch.inference_mode():
                codes.append(classes[model(x).argmax(1).item()])
    return " ".join(codes)


with gr.Blocks(title="Hieroglyph Translator") as demo:
    gr.Markdown("# Hieroglyph Translator\nUpload sign images named in reading "
                "order, or type Gardiner codes.")
    files = gr.File(file_count="multiple", file_types=["image"], type="filepath")
    codes = gr.Textbox(label="Gardiner codes (you can correct them)")
    button = gr.Button("Translate", variant="primary")
    english = gr.Textbox(label="English")
    arabic = gr.Textbox(label="العربية", rtl=True)
    files.change(recognize, files, codes)
    button.click(lambda c: translate(c) if c.strip() else ("", ""), codes, [english, arabic])

if __name__ == "__main__":
    demo.launch()

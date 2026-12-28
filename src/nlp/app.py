"""Images -> VGG16 -> Gardiner codes -> meaning.  Run: python -m src.nlp.app"""
import json
import re
from pathlib import Path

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


def recognize(files):
    """Images are read in file-name order: 1.png, 2.png, ..."""
    codes = []
    for f in sorted(files or [], key=natural):
        x = eval_tf(Image.open(f).convert("L")).unsqueeze(0)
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

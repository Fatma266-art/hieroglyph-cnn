
import csv
import json
from pathlib import Path

import torch
import gradio as gr

from src.data import get_transforms
from src.models.vgg16 import VGG16
from src.utils import get_device
from gradcam import generate_gradcam


# ==========================================
# 1. Load Classes and Gardiner Information
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parents[1]

with open(ROOT / "classes.json", encoding="utf-8") as f:
    classes = json.load(f)

with open(
    BASE_DIR / "gardiner_table.csv",
    encoding="utf-8-sig",
    newline=""
) as f:
    table = {
        row["code"]: row
        for row in csv.DictReader(f)
    }

if not isinstance(classes, list):
    raise ValueError("classes.json must contain a list of class names.")

if not classes:
    raise ValueError("No classes found in classes.json.")


# ==========================================
# 2. Load Trained Model
# ==========================================

device = get_device()

model = VGG16(num_classes=len(classes))

checkpoint_path =ROOT / "vgg16.pth"

if not checkpoint_path.exists():
    raise FileNotFoundError("vgg16.pth was not found.")

state_dict = torch.load(
    checkpoint_path,
    map_location="cpu"
)

if isinstance(state_dict, dict) and "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]

model.load_state_dict(state_dict)
model.to(device)
model.eval()


# ==========================================
# 3. Image Preprocessing
# ==========================================

_, eval_tf = get_transforms(64)

CONFIDENCE_THRESHOLD = 0.50
TOP_K = min(3, len(classes))


# ==========================================
# 4. Describe Hieroglyph
# ==========================================

def describe(code):

    row = table.get(code)

    if row is None:
        return f"""
### {code}

Gardiner information is not available in the database.
"""

    meaning = row.get("meaning", "")
    sign_type = row.get("sign_type", "")
    transliteration = row.get("transliteration", "")
    arabic = row.get("arabic", "")
    note = row.get("note", "")

    result = f"""
## Hieroglyph: {code}

**Meaning:** {meaning if meaning else "Not available"}

**Sign Type:** {sign_type if sign_type else "Not specified"}

"""

    if transliteration:
        result += f"**Transliteration:** `{transliteration}`\n\n"

    if arabic:
        result += f"**Approximate Arabic Equivalent:** {arabic}\n\n"
    else:
        result += "**Arabic Equivalent:** Not available\n\n"

    if note:
        result += f"**Note:** {note}\n\n"

    return result


# ==========================================
# 5. Prediction Function
# ==========================================


def predict(image):

    if image is None:
        return {}, "Please upload an image first.", None, None

    try:
        # 1. Convert image to grayscale
        image = image.convert("L")

        # 2. Preprocessing
        input_tensor = eval_tf(image).unsqueeze(0).to(device)

        # 3. Prediction
        with torch.inference_mode():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        # 4. Top-K predictions
        top_probs, top_indices = torch.topk(
            probabilities,
            k=TOP_K
        )

        predictions = {
            classes[index.item()]: float(probability.item())
            for probability, index in zip(top_probs, top_indices)
        }

        best_code = classes[top_indices[0].item()]
        confidence = top_probs[0].item()

        # 5. Generate Grad-CAM
        cam_code, cam_confidence, heatmap, overlay = generate_gradcam(
            image,
            model,
            classes,
            eval_tf,
            device
        )

        # 6. Prediction details
        if confidence < CONFIDENCE_THRESHOLD:

            details = f"""
## Low Confidence Prediction

The model is not sufficiently confident about this image.

**Best Prediction:** `{best_code}`

**Confidence:** {confidence:.2%}

Please try uploading a clearer image with one centered hieroglyph.

---

{describe(best_code)}
"""

        else:

            details = f"""
## Prediction Result

**Predicted Class:** `{best_code}`

**Confidence:** {confidence:.2%}

---

{describe(best_code)}

---

## Grad-CAM Explanation

The heatmap highlights image regions that contributed
to the model's prediction.
"""

        return predictions, details, heatmap, overlay

    except Exception as error:

        return {}, f"""
## Prediction Error

Something went wrong while processing the image.

`{str(error)}`
""", None, None



# ==========================================
# 6. Build Gradio Interface
# ==========================================

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="Egyptian Hieroglyph Recognition"
) as demo:

    gr.Markdown(
        """
        # Egyptian Hieroglyph Recognition

        Upload a hieroglyphic image to identify its Gardiner code
        and explore its meaning, transliteration, and sign type.

        **Powered by VGG16 Deep Learning Model**
        """
    )

    with gr.Row():

        with gr.Column(scale=1):

            image_input = gr.Image(
                type="pil",
                image_mode="L",
                label="Upload a Hieroglyph",
                height=350
            )

            predict_button = gr.Button(
                "Recognize Hieroglyph",
                variant="primary"
            )

            clear_button = gr.Button("Clear")

        with gr.Column(scale=1):

            prediction_output = gr.Label(
                num_top_classes=TOP_K,
                label="Top Predictions"
            )

            details_output = gr.Markdown(
                label="Hieroglyph Information"
            )

    gr.Markdown("## Grad-CAM Visualization")

    with gr.Row():

        heatmap_output = gr.Image(
            label="Grad-CAM Heatmap",
            height=300
        )

        overlay_output = gr.Image(
            label="Grad-CAM Overlay",
            height=300
        )

    gr.Markdown(
        """
        ---
        **Note:** Predictions are based on the model's learned classes.
        Confidence scores are model probabilities, not guaranteed accuracy.
        """
    )
    predict_button.click(
        fn=predict,
        inputs=image_input,
        outputs=[
            prediction_output,
            details_output,
            heatmap_output,
            overlay_output
        ]
    )

    clear_button.click(
        fn=lambda: (None, {}, "", None, None),
        inputs=None,
        outputs=[
            image_input,
            prediction_output,
            details_output,
            heatmap_output,
            overlay_output
        ]
    )

# ==========================================
# 7. Launch Application
# ==========================================

if __name__ == "__main__":

    demo.launch()

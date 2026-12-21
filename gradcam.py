
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image


def generate_gradcam(image, model, classes, transform, device):
    """
    Generate Grad-CAM for the predicted class.

    Returns:
        prediction: predicted Gardiner code
        confidence: prediction probability
        heatmap_img: colored heatmap
        overlay_img: heatmap over original image
    """

    # 1. Prepare image
    image = image.convert("L")
    original = image.resize((64, 64))

    x = transform(image).unsqueeze(0).to(device)

    # 2. Find the last convolutional layer automatically
    target_layer = next(
        layer for layer in reversed(list(model.features))
        if isinstance(layer, nn.Conv2d)
    )

    activations = {}

    # 3. Capture feature maps
    def forward_hook(module, inputs, output):
        activations["features"] = output

        output.register_hook(
            lambda grad: activations.update({"gradients": grad})
        )

    handle = target_layer.register_forward_hook(forward_hook)

    model.eval()
    model.zero_grad(set_to_none=True)

    # 4. Forward pass
    output = model(x)

    probabilities = torch.softmax(output, dim=1)
    class_idx = output.argmax(dim=1).item()

    confidence = probabilities[0, class_idx].item()
    prediction = classes[class_idx]

    # 5. Backpropagation for predicted class
    score = output[0, class_idx]
    score.backward()

    handle.remove()

    # 6. Calculate Grad-CAM
    feature_maps = activations["features"]
    gradients = activations["gradients"]

    weights = gradients.mean(dim=(2, 3), keepdim=True)

    cam = (weights * feature_maps).sum(dim=1)
    cam = F.relu(cam)

    cam = F.interpolate(
        cam.unsqueeze(1),
        size=(64, 64),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    cam = cam.detach().cpu().numpy()

    # Normalize heatmap
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    # 7. Convert heatmap to RGB
    heatmap = plt.get_cmap("jet")(cam)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)

    heatmap_img = Image.fromarray(heatmap)

    # 8. Overlay with original image
    original_rgb = original.convert("RGB")
    overlay_img = Image.blend(
        original_rgb,
        heatmap_img,
        alpha=0.4
    )

    return prediction, confidence, heatmap_img, overlay_img

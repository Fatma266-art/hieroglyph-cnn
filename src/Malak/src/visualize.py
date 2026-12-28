import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torch import nn


def plot_history(history, title):
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric in zip(axes, ("loss", "acc")):
        axis.plot(epochs, [row[f"train_{metric}"] for row in history], label="train")
        axis.plot(epochs, [row[f"val_{metric}"] for row in history], label="validation")
        axis.set_xlabel("epoch")
        axis.set_ylabel(metric)
        axis.legend()
    figure.suptitle(title)
    plt.show()


def plot_confusion_matrix(true_labels, predicted_labels, class_names, title):
    figure, axis = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay.from_predictions(
        true_labels,
        predicted_labels,
        labels=range(len(class_names)),
        display_labels=class_names,
        xticks_rotation=90,
        colorbar=False,
        ax=axis,
    )
    axis.set_title(title)
    plt.show()


@torch.no_grad()
def plot_feature_maps(model, image, max_maps=8):
    model.eval()
    activation = image.unsqueeze(0).to(next(model.parameters()).device)
    block = 0
    for layer in model.features:
        activation = layer(activation)
        if not isinstance(layer, nn.MaxPool2d):
            continue
        block += 1
        figure, axes = plt.subplots(1, max_maps, figsize=(2 * max_maps, 2.4))
        for index, axis in enumerate(axes):
            axis.imshow(activation[0, index].cpu(), cmap="viridis")
            axis.set_title(f"map {index}")
            axis.axis("off")
        figure.suptitle(f"Block {block}: {tuple(activation.shape[1:])}")
        plt.show()

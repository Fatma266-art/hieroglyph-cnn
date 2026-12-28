"""حفظ نتائج كل موديل في results/models/<name>.json عشان compare_models.py يجمعها.

أي حد في الفريق يقدر يستخدم save_result() مع موديله، وهيظهر في جدول المقارنة تلقائيًا.
"""
import json
import os

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

RESULTS_DIR = "results"
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def plot_curves(history, name, stage_boundary=None):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    x = list(range(1, len(history) + 1))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(x, [h["train_loss"] for h in history], label="train")
    ax[0].plot(x, [h["val_loss"] for h in history], label="val")
    ax[0].set_title(f"{name} - loss")
    ax[1].plot(x, [h["train_acc"] for h in history], label="train")
    ax[1].plot(x, [h["val_acc"] for h in history], label="val")
    ax[1].set_title(f"{name} - accuracy")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend()
        if stage_boundary:
            a.axvline(stage_boundary + 0.5, color="gray", linestyle="--")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, f"{name}_curves.png"), dpi=130)
    plt.close(fig)


def plot_confusion(test, classes, name):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    cm = confusion_matrix(test["trues"], test["preds"], labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(11, 11))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=ax, xticks_rotation=90, colorbar=False, values_format="d"
    )
    ax.set_title(f"{name} - confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, f"{name}_confusion.png"), dpi=130)
    plt.close(fig)


def save_result(name, display_name, test, history, total_params, trainable_params,
                train_time_sec, classes=None, extra=None, stage_boundary=None):
    """test = ناتج utils.evaluate(model, loaders['test'])."""
    macro_f1 = f1_score(test["trues"], test["preds"], average="macro", zero_division=0)
    result = {
        "name": name,
        "model": display_name,
        "test_acc": test["acc"],
        "test_loss": test["loss"],
        "macro_f1": macro_f1,
        "best_val_acc": max(h["val_acc"] for h in history),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "train_time_sec": float(train_time_sec),
        "epochs": len(history),
        "extra": extra or {},
        "history": history,
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(MODELS_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    plot_curves(history, name, stage_boundary)
    if classes is not None:
        plot_confusion(test, classes, name)
    print(f"[saved] {display_name}: test_acc={test['acc']:.4f} macro_f1={macro_f1:.4f} "
          f"params={total_params:,} time={train_time_sec/60:.1f} min")
    return result

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_metrics(true_labels, predicted_labels):
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1_score),
    }


def save_metrics(model_name, metrics, folder="results"):
    Path(folder).mkdir(exist_ok=True)
    path = Path(folder) / f"{model_name}.json"
    path.write_text(json.dumps(metrics, indent=2))
    return path

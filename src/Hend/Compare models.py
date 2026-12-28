"""جدول المقارنة النهائي بين كل الموديلات: الدقة، عدد الـ parameters، زمن التدريب.

بيقرا كل results/models/*.json (اللي بتتكتب بـ src.results.save_result) ويطلّع:
    results/comparison.csv
    results/comparison.md
    results/plots/comparison.png

التشغيل:
    python compare_models.py
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import pandas as pd

from src.results import MODELS_DIR, PLOTS_DIR, RESULTS_DIR


def load_results():
    rows = []
    for path in sorted(glob.glob(os.path.join(MODELS_DIR, "*.json"))):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        rows.append({
            "Model": r["model"],
            "Test Acc (%)": r["test_acc"] * 100,
            "Macro-F1 (%)": r["macro_f1"] * 100,
            "Total Params (M)": r["total_params"] / 1e6,
            "Trainable Params (M)": r["trainable_params"] / 1e6,
            "Train Time (min)": r["train_time_sec"] / 60,
            "Epochs": r["epochs"],
        })
    return pd.DataFrame(rows)


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    df = load_results()
    if df.empty:
        raise SystemExit(f"مفيش نتائج في {MODELS_DIR}. شغّلي سكريبتات التدريب الأول.")

    df = df.sort_values("Test Acc (%)", ascending=False).reset_index(drop=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(RESULTS_DIR, "comparison.csv"), index=False)

    shown = df.copy()
    for c, nd in [("Test Acc (%)", 2), ("Macro-F1 (%)", 2), ("Total Params (M)", 2),
                  ("Trainable Params (M)", 2), ("Train Time (min)", 1)]:
        shown[c] = shown[c].map(lambda v, nd=nd: f"{v:.{nd}f}")
    md = to_markdown(shown)
    with open(os.path.join(RESULTS_DIR, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)

    fig, ax = plt.subplots(1, 3, figsize=(16, max(3.5, 0.55 * len(df) + 1.5)))
    order = df.iloc[::-1]
    for a, col, title in zip(
        ax,
        ["Test Acc (%)", "Total Params (M)", "Train Time (min)"],
        ["Test accuracy (%)", "Total parameters (M)", "Training time (min)"],
    ):
        a.barh(order["Model"], order[col], color="#3b7dd8")
        a.set_title(title)
        a.grid(axis="x", alpha=0.3)
    for a in ax[1:]:
        a.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "comparison.png"), dpi=140)
    plt.close(fig)
    print(f"\nsaved: {RESULTS_DIR}/comparison.csv, comparison.md, plots/comparison.png")


if __name__ == "__main__":
    main()

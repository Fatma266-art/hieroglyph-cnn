"""Optuna: ضبط hyperparameters لمرحلة Feature Extraction في Inception v3.

بيضبط: learning rate, dropout, batch size.
(utils.train بيستخدم Adam بدون weight decay، فبنضبط بس اللي train_inception.py هيقدر يستخدمه.)

بيشتغل على subset ثابت ومتوازن (stratified) من train/val، والـ test عمره ما بيتستخدم هنا.
النتيجة بتتحفظ في results/optuna_inception_best.json وبيقراها train_inception.py.

التشغيل:
    python optuna_inception.py --trials 10 --epochs 4
"""
import argparse
import gc
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import optuna
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from src.data import SEED, get_loaders, set_seed
from src.models.inception_v3 import build_inception_v3
from src.utils import evaluate, get_device

BEST_PATH = "results/optuna_inception_best.json"
TRIALS_PATH = "results/optuna_inception_trials.csv"
PLOT_PATH = "results/plots/optuna_inception_trials.png"


def stratified_subset(ds, fraction):
    if fraction >= 1.0:
        return ds
    idx = np.arange(len(ds))
    keep, _ = train_test_split(idx, train_size=fraction, stratify=ds.labels, random_state=SEED)
    return Subset(ds, sorted(keep.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=4, help="epochs لكل trial")
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.5)
    args = ap.parse_args()

    device = get_device()
    set_seed(SEED)

    # get_loaders مرة واحدة بس (تحميل الداتا + حساب الـ labels بياخد وقت)
    base_loaders, classes = get_loaders(batch_size=32, size=299, pretrained=True)
    num_classes = len(classes)
    train_sub = stratified_subset(base_loaders["train"].dataset, args.train_frac)
    val_sub = stratified_subset(base_loaders["val"].dataset, args.val_frac)
    val_loader = DataLoader(val_sub, batch_size=64, shuffle=False)
    print(f"tuning train={len(train_sub)} val={len(val_sub)} classes={num_classes}")

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        dropout = round(trial.suggest_float("dropout", 0.2, 0.6, step=0.1), 2)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

        set_seed(SEED)
        model = build_inception_v3(num_classes, dropout=dropout, freeze_backbone=True).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
        crit = nn.CrossEntropyLoss()
        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
        best = 0.0
        try:
            for ep in range(args.epochs):
                model.train()
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad()
                    loss = crit(model(x), y)
                    loss.backward()
                    opt.step()
                v = evaluate(model, val_loader, device, crit)
                best = max(best, v["acc"])
                trial.report(v["acc"], ep)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        finally:
            model.to("cpu")
            del model, opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return best

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1),
        study_name="hiero_inception_head",
    )
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=args.trials)
    tuning_time = time.perf_counter() - t0

    print(f"best val acc: {study.best_value:.4f}")
    print("best params:", study.best_params)

    os.makedirs("results/plots", exist_ok=True)
    with open(BEST_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "best_params": study.best_params,
            "best_value": study.best_value,
            "n_trials": args.trials,
            "tuning_epochs": args.epochs,
            "tuning_time_sec": tuning_time,
        }, f, indent=2)

    df = study.trials_dataframe()
    df.to_csv(TRIALS_PATH, index=False)

    done = df[df["state"] == "COMPLETE"]
    plt.figure(figsize=(8, 4))
    sc = plt.scatter(done["number"], done["value"], c=np.log10(done["params_lr"]), cmap="viridis", s=90)
    plt.colorbar(sc, label="log10(lr)")
    plt.xlabel("trial")
    plt.ylabel("best val acc")
    plt.title("Optuna - completed trials")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=130)
    plt.close()


if __name__ == "__main__":
    main()

"""Transfer Learning بـ Inception v3: Feature Extraction ثم Fine-tuning.

المرحلة 1: الـ backbone متجمّد، بنتدرب على الـ fc الجديدة بس.
المرحلة 2: بنحمّل أحسن checkpoint من المرحلة 1، ونفك تجميد Mixed_7a/7b/7c،
           ونكمل بـ lr أصغر (lr * ft-lr-factor).

الـ hyperparameters بتتقرأ من results/optuna_inception_best.json لو موجود
(شغّلي optuna_inception.py الأول)، وممكن تتعمل override من الـ CLI.

التشغيل:
    python train_inception.py
    python train_inception.py --lr 5e-4 --dropout 0.3 --batch-size 32
"""
import argparse
import json
import os
import time

import torch

from src.data import SEED, get_loaders, set_seed
from src.models.inception_v3 import build_inception_v3, unfreeze_last_blocks
from src.results import count_params, save_result
from src.utils import evaluate, get_device, train

OPTUNA_BEST = "results/optuna_inception_best.json"


def load_best_params():
    if os.path.exists(OPTUNA_BEST):
        with open(OPTUNA_BEST, encoding="utf-8") as f:
            return json.load(f)["best_params"]
    return {}


def load_ckpt(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))


def main():
    best = load_best_params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=best.get("lr", 1e-3))
    ap.add_argument("--dropout", type=float, default=best.get("dropout", 0.5))
    ap.add_argument("--batch-size", type=int, default=best.get("batch_size", 32))
    ap.add_argument("--head-epochs", type=int, default=15)
    ap.add_argument("--ft-epochs", type=int, default=15)
    ap.add_argument("--ft-lr-factor", type=float, default=0.1)
    args = ap.parse_args()

    print("hyperparameters:", {"lr": args.lr, "dropout": args.dropout, "batch_size": args.batch_size,
                               "source": "optuna" if best else "defaults"})

    set_seed(SEED)
    device = get_device()
    loaders, classes = get_loaders(batch_size=args.batch_size, size=299, pretrained=True)
    num_classes = len(classes)
    os.makedirs("checkpoints", exist_ok=True)
    head_ckpt = "checkpoints/inception_v3_head.pth"
    ft_ckpt = "checkpoints/inception_v3_finetuned.pth"
    common_extra = {"lr": args.lr, "dropout": args.dropout, "batch_size": args.batch_size, "size": 299}

    # ---------- المرحلة 1: Feature Extraction ----------
    model = build_inception_v3(num_classes, dropout=args.dropout, freeze_backbone=True)
    total, trainable_fe = count_params(model)
    print(f"[FE] params total={total:,} trainable={trainable_fe:,}")

    t0 = time.perf_counter()
    hist_fe = train(model, loaders, epochs=args.head_epochs, lr=args.lr, device=device, save_path=head_ckpt)
    time_fe = time.perf_counter() - t0

    load_ckpt(model, head_ckpt, device)
    test_fe = evaluate(model, loaders["test"], device)
    save_result(
        "inception_v3_feature_extraction", "Inception v3 (Feature Extraction)",
        test_fe, hist_fe, total, trainable_fe, time_fe, classes=classes,
        extra={**common_extra, "stage": "feature_extraction"},
    )

    # ---------- المرحلة 2: Fine-tuning ----------
    unfreeze_last_blocks(model)
    _, trainable_ft = count_params(model)
    ft_lr = args.lr * args.ft_lr_factor
    print(f"[FT] trainable={trainable_ft:,} lr={ft_lr:g}")

    t0 = time.perf_counter()
    hist_ft = train(model, loaders, epochs=args.ft_epochs, lr=ft_lr, device=device, save_path=ft_ckpt)
    time_ft = time.perf_counter() - t0

    best_fe_val = max(h["val_acc"] for h in hist_fe)
    best_ft_val = max(h["val_acc"] for h in hist_ft)
    if best_ft_val < best_fe_val:
        print(f"[warning] fine-tuning val_acc ({best_ft_val:.4f}) أقل من feature extraction ({best_fe_val:.4f})")

    load_ckpt(model, ft_ckpt, device)
    test_ft = evaluate(model, loaders["test"], device)

    # زمن الـ fine-tuning في الجدول = المرحلتين معًا (الـ FT بيعتمد على المرحلة 1)
    combined = [{**h, "stage": "feature_extraction"} for h in hist_fe] + \
               [{**h, "stage": "fine_tuning"} for h in hist_ft]
    save_result(
        "inception_v3_finetuned", "Inception v3 (Fine-tuning)",
        test_ft, combined, total, trainable_ft, time_fe + time_ft, classes=classes,
        extra={**common_extra, "stage": "fine_tuning", "ft_lr": ft_lr,
               "time_feature_extraction_sec": time_fe, "time_fine_tuning_sec": time_ft,
               "best_val_acc_feature_extraction": best_fe_val,
               "best_val_acc_fine_tuning": best_ft_val},
        stage_boundary=len(hist_fe),
    )


if __name__ == "__main__":
    main()

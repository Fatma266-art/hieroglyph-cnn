"""تدريب DenseNet121.

التشغيل (من root المشروع عشان classes.json و splits.json):
    python train_densenet121.py                    # from scratch, 64x64, قناة واحدة
    python train_densenet121.py --pretrained       # ImageNet, 224x224, 3 قنوات
"""
import argparse
import os
import time

import torch

from src.data import SEED, get_loaders, set_seed
from src.models.densenet121 import build_densenet121
from src.results import count_params, save_result
from src.utils import evaluate, get_device, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--size", type=int, default=None, help="الافتراضي 64 (scratch) أو 224 (pretrained)")
    ap.add_argument("--pretrained", action="store_true")
    args = ap.parse_args()

    size = args.size or (224 if args.pretrained else 64)
    name = "densenet121_pretrained" if args.pretrained else "densenet121_scratch"
    display = "DenseNet121 (ImageNet pretrained)" if args.pretrained else "DenseNet121 (from scratch)"

    set_seed(SEED)
    device = get_device()
    print(f"device={device} size={size} pretrained={args.pretrained}")

    loaders, classes = get_loaders(
        batch_size=args.batch_size, size=size, pretrained=args.pretrained
    )
    model = build_densenet121(
        len(classes), in_channels=3 if args.pretrained else 1, pretrained=args.pretrained
    )
    total, trainable = count_params(model)
    print(f"params: total={total:,} trainable={trainable:,}")

    os.makedirs("checkpoints", exist_ok=True)
    ckpt = f"checkpoints/{name}.pth"

    t0 = time.perf_counter()
    history = train(model, loaders, epochs=args.epochs, lr=args.lr, device=device, save_path=ckpt)
    train_time = time.perf_counter() - t0

    # التقييم على الـ test بأفضل checkpoint (حسب val_acc)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    test = evaluate(model, loaders["test"], device)

    save_result(
        name, display, test, history, total, trainable, train_time,
        classes=classes,
        extra={"lr": args.lr, "batch_size": args.batch_size, "size": size,
               "pretrained": args.pretrained},
    )


if __name__ == "__main__":
    main()

import torch, torch.nn as nn

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def evaluate(model, loader, device=None, criterion=None):
    device = device or get_device()
    criterion = criterion or nn.CrossEntropyLoss()
    model.eval(); loss_sum, correct, n = 0, 0, 0
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * len(y)
            p = out.argmax(1)
            correct += (p == y).sum().item(); n += len(y)
            preds += p.cpu().tolist(); trues += y.cpu().tolist()
    return {"loss": loss_sum/n, "acc": correct/n, "preds": preds, "trues": trues}

def train(model, loaders, epochs=30, lr=1e-3, device=None, save_path="model.pth"):
    device = device or get_device()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    history, best = [], 0
    for ep in range(epochs):
        model.train(); tl, c, n = 0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x); loss = crit(out, y)
            loss.backward(); opt.step()
            tl += loss.item() * len(y); c += (out.argmax(1) == y).sum().item(); n += len(y)
        v = evaluate(model, loaders["val"], device, crit)
        history.append({"epoch": ep+1, "train_loss": tl/n, "train_acc": c/n,
                        "val_loss": v["loss"], "val_acc": v["acc"]})
        print(f"ep {ep+1}: train_acc={c/n:.3f} val_acc={v['acc']:.3f}")
        if v["acc"] > best:
            best = v["acc"]; torch.save(model.state_dict(), save_path)
    return history

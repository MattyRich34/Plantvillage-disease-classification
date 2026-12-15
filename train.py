import argparse
import copy
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from datasets import make_loader
from models import build_model, count_params
from utils import IMG_SIZE, get_device, set_seed

# Defaults: same as the Fashion-MNIST lab (Adam, lr=1e-3, 20 epochs).
DEFAULTS = {
    "cnn": {"epochs": 20, "lr": 1e-3},
}


def evaluate(model, loader, loss_fn, device):
    model.eval()                         # eval mode: dropout OFF
    total_loss, preds_all, labels_all = 0.0, [], []
    with torch.no_grad():                # no gradients needed when only measuring
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)                    # [B, 38] class scores
            loss = loss_fn(logits, labels)            # mean loss over this batch
            total_loss += loss.item() * labels.size(0)  # x batch size -> sum
            preds_all.append(logits.argmax(dim=1).cpu())
            labels_all.append(labels.cpu())
    preds = torch.cat(preds_all).numpy()
    labels = torch.cat(labels_all).numpy()
    acc = float((preds == labels).mean())
    # Macro-F1: F1 for each class, then the plain average over the 38
    # classes, so small classes count as much as big ones (required metric).
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    return total_loss / len(labels), acc, macro_f1


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()                        # train mode: dropout ON
    run_loss, run_correct, run_total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)           # 1. forward: guess
        loss = loss_fn(logits, labels)   # 2. measure how wrong
        optimizer.zero_grad()            # 3. erase old gradients
        loss.backward()                  # 4. compute gradients
        optimizer.step()                 # 5. update w and b

        bs = labels.size(0)
        run_loss += loss.item() * bs
        run_correct += (logits.argmax(dim=1) == labels).sum().item()
        run_total += bs
    return run_loss / run_total, run_correct / run_total


def plot_curves(history, model_name, out_path): # history is a list with one dictionary per epoch. ep = just the epoch number
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4)) # 2 charts side by side a1 = loss, a2 = accuracy
    a1.plot(ep, [h["train_loss"] for h in history], label="train")
    a1.plot(ep, [h["val_loss"] for h in history], label="validation")
    a1.set(title=f"{model_name}: loss", xlabel="epoch", ylabel="cross-entropy loss") # Left chart: training loss vs. validation loss per epoch
    a2.plot(ep, [h["train_acc"] for h in history], label="train")
    a2.plot(ep, [h["val_acc"] for h in history], label="validation")
    a2.set(title=f"{model_name}: accuracy", xlabel="epoch", ylabel="accuracy") # Right chart: training accuracy vs. validation accuracy per epoch
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig) # Grid + legend on both, then save and close


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn"], default="cnn")
    ap.add_argument("--data-dir", required=True, help="the 'color' folder")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    epochs = args.epochs or DEFAULTS[args.model]["epochs"]
    lr = args.lr or DEFAULTS[args.model]["lr"]
    img_size = IMG_SIZE[args.model]

    set_seed(args.seed)
    device = get_device()
    classes = json.loads((Path(args.splits_dir) / "classes.json").read_text())
    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    train_loader = make_loader("train", args.data_dir, img_size, args.splits_dir,
                               args.batch_size, args.workers)
    val_loader = make_loader("val", args.data_dir, img_size, args.splits_dir,
                             args.batch_size, args.workers)

    model = build_model(args.model, len(classes)).to(device)
    print(f"Model: {args.model} | parameters: {count_params(model):,} | "
          f"input {img_size}x{img_size} | device: {device}")
    print(f"Train: {len(train_loader.dataset)} images | Val: {len(val_loader.dataset)} images")
    print(f"Adam lr={lr} | epochs={epochs} | batch size={args.batch_size}")

    loss_fn = nn.CrossEntropyLoss()      # takes raw logits + integer labels
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    best_val_acc, best_state, best_epoch = -1.0, None, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        va_loss, va_acc, va_f1 = evaluate(model, val_loader, loss_fn, device)
        secs = time.time() - t0

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, val_f1=va_f1,
                            seconds=round(secs, 1)))

        # Keep the best epoch by validation accuracy (deepcopy, otherwise the
        # saved copy would keep changing along with the live weights)
        mark = ""
        if va_acc > best_val_acc:
            best_val_acc, best_epoch = va_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
            mark = "  *best*"

        print(f"epoch {epoch:2d}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} macro-F1 {va_f1:.4f} | "
              f"{secs:.0f}s{mark}")

    print(f"Training took {(time.time() - start) / 60:.1f} min")

    # Save the best weights for evaluate.py
    ckpt_path = Path("checkpoints") / f"{args.model}_best.pt"
    best = history[best_epoch - 1]
    torch.save({"model": args.model, "state_dict": best_state, "classes": classes,
                "epoch": best_epoch, "val_acc": best["val_acc"], "val_f1": best["val_f1"],
                "args": vars(args)}, ckpt_path)

    # Save history + learning curves for the report
    hist_path = Path("results") / f"{args.model}_history.csv"
    with open(hist_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    plot_curves(history, args.model, Path("results") / f"{args.model}_curves.png")

    print(f"Best epoch {best_epoch}: val acc {best['val_acc']:.4f}, "
          f"macro-F1 {best['val_f1']:.4f} -> saved {ckpt_path}")


if __name__ == "__main__": 
    main()

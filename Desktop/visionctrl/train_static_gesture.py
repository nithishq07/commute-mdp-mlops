"""
Trains StaticGestureMLP on data collected via tools/collect_static_data.py.

Designed to run either locally or on Google Colab (per VisionCtrl project
notes) — no GPU required for a model this small, but Colab is convenient
for keeping training separate from the live-inference machine.

Expects data/static/<gesture_name>.npy files, each a (N, 53) float32 array
produced by src.features.build_feature_vector.

Usage:
    python train_static_gesture.py --data-dir data/static --epochs 60
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from src import config as cfg
from src.models import StaticGestureMLP


def load_dataset(data_dir: str):
    X, y = [], []
    label_to_idx = {label: i for i, label in enumerate(cfg.STATIC_GESTURES)}
    found_any = False

    for label in cfg.STATIC_GESTURES:
        path = os.path.join(data_dir, f"{label}.npy")
        if not os.path.exists(path):
            print(f"  [skip] no data file for '{label}' ({path})")
            continue
        arr = np.load(path)
        X.append(arr)
        y.append(np.full(len(arr), label_to_idx[label], dtype=np.int64))
        found_any = True
        print(f"  [ok] {label}: {len(arr)} samples")

    if not found_any:
        raise FileNotFoundError(
            f"No .npy data files found under {data_dir}. "
            "Run tools/collect_static_data.py first."
        )

    return np.concatenate(X, axis=0), np.concatenate(y, axis=0), label_to_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/static")
    parser.add_argument("--out", default="models/static_gesture_mlp.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.15)
    args = parser.parse_args()

    print(f"Loading data from {args.data_dir} ...")
    X, y, label_to_idx = load_dataset(args.data_dir)
    print(f"Total samples: {len(X)} across {len(set(y.tolist()))} classes present")

    dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = StaticGestureMLP(num_classes=len(cfg.STATIC_GESTURES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_ds)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(dim=-1)
                correct += (preds == yb).sum().item()
                total += len(yb)
        val_acc = correct / max(total, 1)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.out)

        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_acc={val_acc:.3f}")

    print(f"Best val accuracy: {best_val_acc:.3f}. Saved best checkpoint to {args.out}")


if __name__ == "__main__":
    main()

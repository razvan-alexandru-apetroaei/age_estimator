import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_dataloaders
from model import AgeEstimator


def train_one_epoch(model, loader, mse_loss, ce_loss, optimizer, device, alpha=0.7):
    model.train()
    total_loss, total_mae, n = 0.0, 0.0, 0
    for images, ages, groups in tqdm(loader, leave=False, desc="train"):
        images, ages, groups = images.to(device), ages.to(device), groups.to(device)
        optimizer.zero_grad()
        pred_age, pred_groups = model(images)
        loss = alpha * mse_loss(pred_age, ages) + (1 - alpha) * ce_loss(pred_groups, groups)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total_mae += (pred_age - ages).abs().sum().item()
        n += images.size(0)
    return total_loss / n, total_mae / n


@torch.no_grad()
def evaluate(model, loader, mse_loss, ce_loss, device, alpha=0.7):
    model.eval()
    total_loss, total_mae, n = 0.0, 0.0, 0
    for images, ages, groups in tqdm(loader, leave=False, desc="val"):
        images, ages, groups = images.to(device), ages.to(device), groups.to(device)
        pred_age, pred_groups = model(images)
        loss = alpha * mse_loss(pred_age, ages) + (1 - alpha) * ce_loss(pred_groups, groups)
        total_loss += loss.item() * images.size(0)
        total_mae += (pred_age - ages).abs().sum().item()
        n += images.size(0)
    return total_loss / n, total_mae / n


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_loader, val_loader = get_dataloaders(args.data_dir, batch_size=args.batch_size)
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

    model = AgeEstimator(pretrained=True).to(device)
    mse_loss = nn.MSELoss()
    ce_loss = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(exist_ok=True)

    history = {"train_loss": [], "train_mae": [], "val_loss": [], "val_mae": []}
    best_mae = float("inf")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_mae = train_one_epoch(model, train_loader, mse_loss, ce_loss, optimizer, device)
        val_loss, val_mae = evaluate(model, val_loader, mse_loss, ce_loss, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_mae"].append(tr_mae)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_mae)

        print(f"Epoch {epoch:03d}/{args.epochs} | Train MAE: {tr_mae:.2f} | Val MAE: {val_mae:.2f}")

        if val_mae < best_mae:
            best_mae = val_mae
            torch.save({"model_state_dict": model.state_dict(), "val_mae": val_mae}, weights_dir / "best_model.pth")
            print(f"  -> Saved best model (MAE={val_mae:.2f} years)")

    with open(weights_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nDone. Best Val MAE: {best_mae:.2f} years")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/UTKFace", help="Path to UTKFace folder with .jpg files")
    parser.add_argument("--weights_dir", default="weights")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    main(parser.parse_args())

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, mean_absolute_error
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_dataloaders, AGE_GROUPS
from model import load_model


@torch.no_grad()
def collect_predictions(model, loader, device):
    true_ages, pred_ages, true_groups, pred_groups = [], [], [], []
    model.eval()
    for images, ages, groups in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        pa, pg = model(images)
        true_ages.extend(ages.numpy())
        pred_ages.extend(pa.cpu().clamp(1, 116).numpy())
        true_groups.extend(groups.numpy())
        pred_groups.extend(pg.cpu().argmax(1).numpy())
    return np.array(true_ages), np.array(pred_ages), np.array(true_groups), np.array(pred_groups)


def plot_mae_by_group(true_ages, pred_ages, out_path):
    from dataset import age_to_group, AGE_GROUPS
    group_maes = []
    for i in range(len(AGE_GROUPS)):
        mask = np.array([age_to_group(int(a)) == i for a in true_ages])
        if mask.sum() > 0:
            group_maes.append(mean_absolute_error(true_ages[mask], pred_ages[mask]))
        else:
            group_maes.append(0)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(AGE_GROUPS, group_maes, color="steelblue")
    ax.set_xlabel("Age group")
    ax.set_ylabel("MAE (years)")
    ax.set_title("Mean Absolute Error per Age Group")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")


def plot_confusion(true_groups, pred_groups, out_path):
    cm = confusion_matrix(true_groups, pred_groups)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=AGE_GROUPS, yticklabels=AGE_GROUPS, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Age Group Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")


def plot_scatter(true_ages, pred_ages, out_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true_ages, pred_ages, alpha=0.2, s=5, color="steelblue")
    lim = [0, 116]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("True Age")
    ax.set_ylabel("Predicted Age")
    ax.set_title(f"True vs Predicted Age  (MAE={mean_absolute_error(true_ages, pred_ages):.2f} yrs)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, val_loader = get_dataloaders(args.data_dir, batch_size=64)
    model = load_model(args.weights, device=device)

    true_ages, pred_ages, true_groups, pred_groups = collect_predictions(model, val_loader, device)

    mae = mean_absolute_error(true_ages, pred_ages)
    print(f"\nOverall MAE: {mae:.2f} years")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)
    plot_scatter(true_ages, pred_ages, out_dir / "scatter.png")
    plot_mae_by_group(true_ages, pred_ages, out_dir / "mae_by_group.png")
    plot_confusion(true_groups, pred_groups, out_dir / "confusion_matrix.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/UTKFace")
    parser.add_argument("--weights", default="weights/best_model.pth")
    parser.add_argument("--output_dir", default="assets")
    main(parser.parse_args())

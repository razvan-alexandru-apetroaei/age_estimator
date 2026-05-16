import re
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

# UTKFace age groups used for the classification head
AGE_GROUPS = ["0-12", "13-17", "18-25", "26-35", "36-45", "46-55", "56-65", "66+"]

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

INFERENCE_TRANSFORMS = VAL_TRANSFORMS


def age_to_group(age: int) -> int:
    boundaries = [13, 18, 26, 36, 46, 56, 66]
    for i, b in enumerate(boundaries):
        if age < b:
            return i
    return len(boundaries)


class UTKFaceDataset(Dataset):
    """
    UTKFace images are named: <age>_<gender>_<race>_<timestamp>.jpg
    We parse the age from the filename and ignore the other labels.
    """

    def __init__(self, root: str, transform=None):
        self.transform = transform
        self.samples = []

        pattern = re.compile(r"^(\d+)_\d+_\d+_\d+\.jpg$")
        for path in sorted(Path(root).glob("*.jpg")):
            m = pattern.match(path.name)
            if m:
                age = int(m.group(1))
                if 1 <= age <= 116:  # filter out obvious label errors
                    self.samples.append((path, age))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, age = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        age_group = age_to_group(age)
        return image, torch.tensor(age, dtype=torch.float32), torch.tensor(age_group, dtype=torch.long)


def get_dataloaders(data_dir: str, batch_size: int = 64, val_split: float = 0.15, num_workers: int = 4):
    full_dataset = UTKFaceDataset(data_dir, transform=None)

    n_val = int(len(full_dataset) * val_split)
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    train_ds.dataset = _TransformDataset(train_ds, TRAIN_TRANSFORMS)
    val_ds.dataset = _TransformDataset(val_ds, VAL_TRANSFORMS)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


class _TransformDataset(Dataset):
    """Wraps a Subset to apply a per-split transform after the split."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        path, age = self.subset.dataset.samples[self.subset.indices[idx]]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, torch.tensor(age, dtype=torch.float32), torch.tensor(age_to_group(age), dtype=torch.long)

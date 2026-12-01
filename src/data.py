"""Read prepared official PlantVillage splits; keep validation leaf-disjoint."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def transform_images(train: bool):
    parts = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if train:
        parts += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        ]
    parts += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(parts)


def read_manifest(root, split):
    file = Path(root) / f"manifest_{split}.csv"
    if not file.exists():
        raise FileNotFoundError(f"Missing {file}. Run python -m src.prepare_data first.")
    with open(file, encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise ValueError(f"Empty manifest: {file}")
    return rows


class LeafDataset(Dataset):
    def __init__(self, root, rows, labels, train=False):
        self.root = Path(root)
        self.rows = rows
        self.class_to_idx = {name: idx for idx, name in enumerate(labels)}
        self.transform = transform_images(train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_file = self.root / row["path"]
        with Image.open(image_file) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
            image_tensor = self.transform(image)
        label = self.class_to_idx[row["label"]]
        return image_tensor, label


def split_train_validation(rows, seed=42):
    """5-fold stratified group split; no leaf group overlaps between train/val."""
    classes = {label: idx for idx, label in enumerate(sorted({r["label"] for r in rows}))}
    y = np.array([classes[r["label"]] for r in rows])
    # leaf_id must incorporate label/crop to avoid unrelated IDs colliding.
    groups = np.array([r["label"] + "::" + r["leaf_id"] for r in rows])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(rows)), y, groups))
    train = [rows[int(i)] for i in train_idx]
    val = [rows[int(i)] for i in val_idx]
    train_groups = set(groups[train_idx]); val_groups = set(groups[val_idx])
    assert train_groups.isdisjoint(val_groups), "Data leakage: same leaf in train and validation"
    return train, val


def create_loaders(root, batch_size=32, num_workers=2, seed=42):
    train_rows = read_manifest(root, "train")
    test_rows = read_manifest(root, "test")
    labels = sorted(set(r["label"] for r in train_rows))
    extras = sorted(set(r["label"] for r in test_rows) - set(labels))
    if extras:
        raise ValueError(f"Classes only present in test set: {extras}")
    train, val = split_train_validation(train_rows, seed=seed)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    loaders = {
        "train": DataLoader(LeafDataset(root, train, labels, train=True), shuffle=True, **kw),
        "val": DataLoader(LeafDataset(root, val, labels), shuffle=False, **kw),
        "test": DataLoader(LeafDataset(root, test_rows, labels), shuffle=False, **kw),
    }
    return loaders, labels


def test_loader(root, labels, batch_size=32, num_workers=2):
    rows = read_manifest(root, "test")
    expected = set(labels)
    if not set(r["label"] for r in rows).issubset(expected):
        raise ValueError("Data classes do not match checkpoint classes")
    return DataLoader(LeafDataset(root, rows, labels), batch_size=batch_size,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())

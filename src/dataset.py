"""
PyTorch Dataset and DataLoader utilities for Team T02's ImageNet-10 subset.
Loads the single .npz archive directly into RAM for fast GPU training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def compute_and_save_train_stats(
    npz_path: str | Path,
    splits_dir: str | Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute channel-wise mean and std strictly on the TRAIN split (scaled to [0, 1])
    and cache them in splits_dir/norm_stats.json.
    """
    splits_dir = Path(splits_dir)
    stats_file = splits_dir / "norm_stats.json"
    if stats_file.exists():
        with open(stats_file, "r", encoding="utf-8") as f:
            saved = json.load(f)
        return np.array(saved["mean"], dtype=np.float32), np.array(saved["std"], dtype=np.float32)

    data = np.load(npz_path)
    train_idx = np.load(splits_dir / "train_idx.npy")
    train_imgs = data["train_pool_images"][train_idx].astype(np.float32) / 255.0

    mean = train_imgs.mean(axis=(0, 1, 2))
    std = np.maximum(train_imgs.std(axis=(0, 1, 2)), 1e-6)

    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, f, indent=2)

    return mean.astype(np.float32), std.astype(np.float32)


class ImageNet10Dataset(Dataset):
    """
    In-memory PyTorch Dataset for Team T02 ImageNet-10 (64x64 RGB).

    Args:
        npz_path: Path to dataset/processed/imagenet10_64x64.npz
        splits_dir: Path to dataset/split/
        split: One of {"train", "val", "test", "train_10pct"}
        normalize: If False, returns float32 tensors in [0.0, 1.0] (for VAE).
                   If True, standardizes channels using TRAIN mean/std (for classifiers).
        transform: Optional callable taking a (3, 64, 64) float32 tensor.
    """

    VALID_SPLITS = {"train", "val", "test", "train_10pct"}

    def __init__(
        self,
        npz_path: str | Path = "dataset/processed/imagenet10_64x64.npz",
        splits_dir: str | Path = "dataset/split",
        split: str = "train",
        normalize: bool = False,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        if split not in self.VALID_SPLITS:
            raise ValueError(f"split must be one of {self.VALID_SPLITS}, got '{split}'")

        self.split = split
        self.normalize = normalize
        self.transform = transform

        npz_path = Path(npz_path)
        splits_dir = Path(splits_dir)

        data = np.load(npz_path)
        if split == "test":
            idx = np.load(splits_dir / "test_idx.npy")
            self.images = data["test_images"][idx]
            self.labels = data["test_labels"][idx]
        else:
            idx_file = {
                "train": "train_idx.npy",
                "val": "val_idx.npy",
                "train_10pct": "train_10pct_idx.npy",
            }[split]
            idx = np.load(splits_dir / idx_file)
            self.images = data["train_pool_images"][idx]
            self.labels = data["train_pool_labels"][idx]

        self.mean, self.std = compute_and_save_train_stats(npz_path, splits_dir)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # uint8 (H, W, C) -> float32 (C, H, W) in [0, 1]
        img = torch.from_numpy(self.images[index]).permute(2, 0, 1).float().div_(255.0)

        if self.transform is not None:
            img = self.transform(img)

        if self.normalize:
            mean = torch.from_numpy(self.mean).view(3, 1, 1)
            std = torch.from_numpy(self.std).view(3, 1, 1)
            img = (img - mean) / std

        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return img, label


def get_dataloaders(
    npz_path: str | Path = "dataset/processed/imagenet10_64x64.npz",
    splits_dir: str | Path = "dataset/split",
    batch_size: int = 128,
    normalize: bool = False,
    train_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    num_workers: int = 2,
) -> Dict[str, DataLoader]:
    """
    Create standardized DataLoaders for train, val, test, and train_10pct.
    """
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "val", "test", "train_10pct"):
        is_train = split in ("train", "train_10pct")
        ds = ImageNet10Dataset(
            npz_path=npz_path,
            splits_dir=splits_dir,
            split=split,
            normalize=normalize,
            transform=train_transform if is_train else None,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
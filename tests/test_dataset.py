"""
Tests for PyTorch ImageNet10Dataset and DataLoaders in src/dataset.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import ImageNet10Dataset, get_dataloaders


def _create_dummy_archive(tmp_path: Path) -> tuple[Path, Path]:
    npz_path = tmp_path / "imagenet10_64x64.npz"
    splits_dir = tmp_path / "split"
    splits_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    X_pool = rng.integers(0, 256, size=(100, 64, 64, 3), dtype=np.uint8)
    y_pool = np.repeat(np.arange(10, dtype=np.int64), 10)

    X_test = rng.integers(0, 256, size=(20, 64, 64, 3), dtype=np.uint8)
    y_test = np.repeat(np.arange(10, dtype=np.int64), 2)

    np.savez_compressed(
        npz_path,
        train_pool_images=X_pool,
        train_pool_labels=y_pool,
        test_images=X_test,
        test_labels=y_test,
    )

    train_idx = np.array([i for i in range(100) if i % 10 != 0], dtype=np.int64)  # 90
    val_idx = np.array([i for i in range(100) if i % 10 == 0], dtype=np.int64)    # 10
    train_10pct_idx = train_idx[::9]                                              # 10
    test_idx = np.arange(20, dtype=np.int64)

    np.save(splits_dir / "train_idx.npy", train_idx)
    np.save(splits_dir / "val_idx.npy", val_idx)
    np.save(splits_dir / "train_10pct_idx.npy", train_10pct_idx)
    np.save(splits_dir / "test_idx.npy", test_idx)

    return npz_path, splits_dir


def test_dataloaders_unnormalized_vae_mode(tmp_path: Path) -> None:
    npz_path, splits_dir = _create_dummy_archive(tmp_path)

    loaders = get_dataloaders(
        npz_path=npz_path,
        splits_dir=splits_dir,
        batch_size=16,
        normalize=False,
        num_workers=0,
    )

    assert set(loaders.keys()) == {"train", "val", "test", "train_10pct"}
    imgs, lbls = next(iter(loaders["train"]))
    assert imgs.shape == (16, 3, 64, 64)
    assert imgs.dtype == torch.float32
    assert 0.0 <= imgs.min().item() and imgs.max().item() <= 1.0
    assert lbls.dtype == torch.long


def test_dataset_normalized_classifier_mode(tmp_path: Path) -> None:
    npz_path, splits_dir = _create_dummy_archive(tmp_path)

    ds_val = ImageNet10Dataset(
        npz_path=npz_path,
        splits_dir=splits_dir,
        split="val",
        normalize=True,
    )
    assert len(ds_val) == 10
    assert (splits_dir / "norm_stats.json").exists()

    with open(splits_dir / "norm_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    assert len(stats["mean"]) == 3 and len(stats["std"]) == 3

    img, label = ds_val[0]
    assert img.shape == (3, 64, 64)
    assert label.dtype == torch.long


def test_invalid_split_raises(tmp_path: Path) -> None:
    npz_path, splits_dir = _create_dummy_archive(tmp_path)
    with pytest.raises(ValueError):
        ImageNet10Dataset(npz_path=npz_path, splits_dir=splits_dir, split="invalid_split")
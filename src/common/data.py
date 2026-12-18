"""
Shared Milestone 2 data loading and TRAIN augmentation for Team T02.
Reuses Milestone 1 processed archive and deterministic split files (seed=42):
  - dataset/processed/imagenet10_64x64.npz
  - dataset/split/train_idx.npy, val_idx.npy, test_idx.npy
  - dataset/split/train_10pct_idx.npy (fallback: train_10_indices.npy)
  - dataset/split/class_to_idx.json, norm_stats.json
"""

from __future__ import annotations

import json
import random
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

DEFAULT_NPZ_PATH = Path("dataset/processed/imagenet10_64x64.npz")
DEFAULT_SPLITS_DIR = Path("dataset/split")
DEFAULT_IMAGE_SIZE = 64
DEFAULT_SEED = 42


def _pick_key(available: list[str], candidates: Tuple[str, ...], label: str) -> str:
    for key in candidates:
        if key in available:
            return key
    raise KeyError(
        f"Could not find {label} array in .npz archive. "
        f"Tried {candidates}; found keys: {available}"
    )


def resolve_split_paths(splits_dir: str | Path = DEFAULT_SPLITS_DIR) -> Dict[str, Path]:
    """Locate Milestone 1 split index and metadata files."""
    sdir = Path(splits_dir)
    train_10_path = sdir / "train_10pct_idx.npy"
    if not train_10_path.is_file():
        alt = sdir / "train_10_indices.npy"
        if alt.is_file():
            train_10_path = alt

    paths = {
        "train_idx": sdir / "train_idx.npy",
        "val_idx": sdir / "val_idx.npy",
        "train_10pct_idx": train_10_path,
        "test_idx": sdir / "test_idx.npy",
        "class_to_idx": sdir / "class_to_idx.json",
        "norm_stats": sdir / "norm_stats.json",
    }
    required = ("train_idx", "val_idx", "train_10pct_idx", "test_idx", "class_to_idx")
    missing = [f"{k}: {paths[k]}" for k in required if not paths[k].is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required Milestone 1 split files:\n  - " + "\n  - ".join(missing)
        )
    return paths


def load_class_to_idx(splits_dir: str | Path = DEFAULT_SPLITS_DIR) -> Dict[str, Any]:
    """Load canonical Team T02 class mapping."""
    paths = resolve_split_paths(splits_dir)
    with open(paths["class_to_idx"], "r", encoding="utf-8") as f:
        return json.load(f)


def compute_train_norm_stats(
    train_images_uint8: np.ndarray,
    chunk_size: int = 2048,
) -> Tuple[list[float], list[float]]:
    """Compute per-channel RGB mean/std in [0, 1] using TRAIN images only."""
    n = len(train_images_uint8)
    if n == 0:
        raise ValueError("train_images_uint8 is empty.")

    total_pixels = n * train_images_uint8.shape[1] * train_images_uint8.shape[2]
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)

    for start in range(0, n, chunk_size):
        chunk = train_images_uint8[start : start + chunk_size].astype(np.float64) / 255.0
        channel_sum += chunk.sum(axis=(0, 1, 2))
        channel_sq_sum += (chunk ** 2).sum(axis=(0, 1, 2))

    mean = channel_sum / total_pixels
    var = np.maximum(channel_sq_sum / total_pixels - mean ** 2, 1e-12)
    std = np.maximum(np.sqrt(var), 1e-6)
    return [float(x) for x in mean], [float(x) for x in std]


def load_or_create_norm_stats(
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    train_images_uint8: Optional[np.ndarray] = None,
) -> Tuple[list[float], list[float]]:
    """Load cached TRAIN-only norm_stats.json (or compute and cache from TRAIN)."""
    stats_path = Path(splits_dir) / "norm_stats.json"
    if stats_path.is_file():
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        return [float(x) for x in stats["mean"]], [float(x) for x in stats["std"]]

    if train_images_uint8 is None:
        raise FileNotFoundError(
            f"Missing {stats_path} and no TRAIN images provided to compute stats."
        )
    mean, std = compute_train_norm_stats(train_images_uint8)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({"mean": mean, "std": std, "source": "TRAIN_only"}, f, indent=2)
    return mean, std


def load_npz_arrays(
    npz_path: str | Path = DEFAULT_NPZ_PATH,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (pool_images, pool_labels, test_images, test_labels) from the M1 .npz archive."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. "
            "Copy CI_Project/dataset/processed/imagenet10_64x64.npz from Google Drive."
        )
    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)
        pool_img_key = _pick_key(
            keys, ("train_pool_images", "pool_images", "images", "X_pool", "train_images"), "pool images"
        )
        pool_lbl_key = _pick_key(
            keys, ("train_pool_labels", "pool_labels", "labels", "y_pool", "train_labels"), "pool labels"
        )
        test_img_key = _pick_key(
            keys, ("test_images", "X_test", "val_images"), "test images"
        )
        test_lbl_key = _pick_key(
            keys, ("test_labels", "y_test", "val_labels"), "test labels"
        )
        pool_images = data[pool_img_key]
        pool_labels = data[pool_lbl_key]
        test_images = data[test_img_key]
        test_labels = data[test_lbl_key]

    return pool_images, pool_labels, test_images, test_labels


def get_shared_train_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> Callable:
    """
    Single shared TRAIN augmentation used identically across Steps 1, 2, and 5.
    Operates on float32 tensors in [0.0, 1.0] of shape (3, H, W), BEFORE standardization.
    """
    pad = max(1, image_size // 8)  # 8 pixels for 64x64
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomCrop(image_size, padding=pad, padding_mode="reflect"),
    ])


class M2ImageNet10Dataset(Dataset):
    """
    In-memory uint8 ImageNet-10 dataset for Milestone 2.
    Pipeline per sample: uint8 (H, W, 3) -> float32 (3, H, W) in [0, 1]
    -> optional TRAIN transform -> optional TRAIN-only standardization.
    """

    def __init__(
        self,
        images_uint8: np.ndarray,
        labels: np.ndarray,
        indices: Optional[np.ndarray] = None,
        transform: Optional[Callable] = None,
        normalize: bool = False,
        mean: Optional[list[float]] = None,
        std: Optional[list[float]] = None,
    ) -> None:
        if indices is not None:
            self.images = images_uint8[indices]
            self.labels = labels[indices].astype(np.int64)
        else:
            self.images = images_uint8
            self.labels = labels.astype(np.int64)

        self.transform = transform
        self.normalize = normalize
        if self.normalize:
            if mean is None or std is None:
                raise ValueError("mean and std must be provided when normalize=True.")
            self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
            self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        else:
            self.mean = None
            self.std = None

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = torch.from_numpy(self.images[idx].copy()).permute(2, 0, 1).float() / 255.0
        if self.transform is not None:
            img = self.transform(img)
        if self.normalize and self.mean is not None and self.std is not None:
            img = (img - self.mean) / self.std
        return img, int(self.labels[idx])


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def verify_zero_leakage(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    train_10pct_idx: np.ndarray,
) -> None:
    """Assert zero overlap between TRAIN and VAL, and that TRAIN_10% is a strict subset of TRAIN."""
    overlap = np.intersect1d(train_idx, val_idx)
    if len(overlap) != 0:
        raise AssertionError(f"DATA LEAKAGE: {len(overlap)} indices appear in both TRAIN and VAL.")
    if not np.isin(train_10pct_idx, train_idx).all():
        raise AssertionError("SPLIT ERROR: train_10pct_idx contains indices outside TRAIN.")


def build_dataloaders(
    npz_path: str | Path = DEFAULT_NPZ_PATH,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    batch_size: int = 128,
    normalize: bool = True,
    augment_train: bool = True,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    include_test: bool = False,
    pin_memory: Optional[bool] = None,
    drop_last_train: bool = False,
) -> Dict[str, DataLoader]:
    """
    Build unified PyTorch DataLoaders on Milestone 1 splits.

    Args:
        normalize: False -> [0, 1] (AE, VAE, D, FID); True -> TRAIN-standardized (classifiers).
        augment_train: Applies get_shared_train_transform() to TRAIN and TRAIN_10% ONLY.
        include_test: Defaults to False so TEST stays sealed during tuning/model selection.
    """
    paths = resolve_split_paths(splits_dir)
    pool_images, pool_labels, test_images, test_labels = load_npz_arrays(npz_path)

    train_idx = np.load(paths["train_idx"])
    val_idx = np.load(paths["val_idx"])
    train_10pct_idx = np.load(paths["train_10pct_idx"])
    test_idx = np.load(paths["test_idx"])

    verify_zero_leakage(train_idx, val_idx, train_10pct_idx)

    mean, std = None, None
    if normalize:
        mean, std = load_or_create_norm_stats(splits_dir, pool_images[train_idx])

    img_size = int(pool_images.shape[1])
    train_tf = get_shared_train_transform(img_size) if augment_train else None
    use_pin = torch.cuda.is_available() if pin_memory is None else pin_memory

    g_train = torch.Generator()
    g_train.manual_seed(seed)
    g_train10 = torch.Generator()
    g_train10.manual_seed(seed)

    common_loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": use_pin,
        "worker_init_fn": _seed_worker if num_workers > 0 else None,
        "persistent_workers": num_workers > 0,
    }

    loaders: Dict[str, DataLoader] = {
        "train": DataLoader(
            M2ImageNet10Dataset(
                pool_images, pool_labels, train_idx,
                transform=train_tf, normalize=normalize, mean=mean, std=std,
            ),
            shuffle=True,
            drop_last=drop_last_train,
            generator=g_train,
            **common_loader_kwargs,
        ),
        "train_10pct": DataLoader(
            M2ImageNet10Dataset(
                pool_images, pool_labels, train_10pct_idx,
                transform=train_tf, normalize=normalize, mean=mean, std=std,
            ),
            shuffle=True,
            drop_last=False,
            generator=g_train10,
            **common_loader_kwargs,
        ),
        "val": DataLoader(
            M2ImageNet10Dataset(
                pool_images, pool_labels, val_idx,
                transform=None, normalize=normalize, mean=mean, std=std,
            ),
            shuffle=False,
            drop_last=False,
            **common_loader_kwargs,
        ),
    }

    if include_test:
        warnings.warn(
            "TEST loader requested! Open TEST ONLY ONCE per final selected model — "
            "never for tuning, model selection, or fitting Gaussians.",
            UserWarning,
            stacklevel=2,
        )
        loaders["test"] = DataLoader(
            M2ImageNet10Dataset(
                test_images, test_labels, test_idx,
                transform=None, normalize=normalize, mean=mean, std=std,
            ),
            shuffle=False,
            drop_last=False,
            **common_loader_kwargs,
        )

    return loaders
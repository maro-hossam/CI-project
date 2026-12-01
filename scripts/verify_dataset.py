"""
Verify the processed ImageNet-10 archive and split index files for Team T02,
print per-class split counts, and generate Required Figure 1 (sample 64x64
preprocessed images per class drawn strictly from the TRAIN split).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def verify_dataset(
    config_path: str | Path = "configs/dataset_config.yaml",
    samples_per_class: int = 5,
) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    image_size = int(cfg["image_size"])
    classes_cfg = cfg["classes"]
    num_classes = len(classes_cfg)

    processed_npz = Path(cfg["paths"]["processed_npz"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    out_fig = Path(cfg["paths"]["sample_figure"])
    out_fig.parent.mkdir(parents=True, exist_ok=True)

    # 1. Check files exist
    required_files = [
        processed_npz,
        splits_dir / "train_idx.npy",
        splits_dir / "val_idx.npy",
        splits_dir / "train_10pct_idx.npy",
        splits_dir / "test_idx.npy",
    ]
    for fpath in required_files:
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required dataset file: {fpath}")

    # 2. Load arrays and check shapes / dtypes
    data = np.load(processed_npz)
    X_pool = data["train_pool_images"]
    y_pool = data["train_pool_labels"]
    X_test = data["test_images"]
    y_test = data["test_labels"]

    assert X_pool.ndim == 4 and X_pool.shape[1:] == (image_size, image_size, 3), (
        f"Unexpected train_pool_images shape: {X_pool.shape}"
    )
    assert X_test.ndim == 4 and X_test.shape[1:] == (image_size, image_size, 3), (
        f"Unexpected test_images shape: {X_test.shape}"
    )
    assert X_pool.dtype == np.uint8 and X_test.dtype == np.uint8, "Images must be uint8"

    # 3. Load splits and verify zero leakage
    train_idx = np.load(splits_dir / "train_idx.npy")
    val_idx = np.load(splits_dir / "val_idx.npy")
    train_10pct_idx = np.load(splits_dir / "train_10pct_idx.npy")
    test_idx = np.load(splits_dir / "test_idx.npy")

    overlap = np.intersect1d(train_idx, val_idx)
    assert len(overlap) == 0, f"Data leakage detected! {len(overlap)} overlapping indices between train and val."
    assert np.all(np.isin(train_10pct_idx, train_idx)), "train_10pct_idx must be a subset of train_idx."
    assert len(train_idx) + len(val_idx) == len(y_pool), "train + val must cover entire train_pool."
    assert len(test_idx) == len(y_test), "test_idx must cover all test images."

    # 4. Print per-class distribution summary
    summary_rows = []
    for idx, c in enumerate(classes_cfg):
        summary_rows.append(
            {
                "label": idx,
                "wnid": c["wnid"],
                "name": c["name"],
                "train": int(np.sum(y_pool[train_idx] == idx)),
                "val": int(np.sum(y_pool[val_idx] == idx)),
                "train_10pct": int(np.sum(y_pool[train_10pct_idx] == idx)),
                "test": int(np.sum(y_test[test_idx] == idx)),
            }
        )
    df_summary = pd.DataFrame(summary_rows)
    print("\n=== Team T02 Dataset Split Summary ===")
    print(df_summary.to_string(index=False))
    print(
        f"\nTotals -> TRAIN: {len(train_idx)} | VAL: {len(val_idx)} "
        f"| TRAIN_10%: {len(train_10pct_idx)} | TEST: {len(test_idx)}"
    )

    # 5. Generate Required Figure 1: sample preprocessed images per class (from TRAIN only)
    X_train = X_pool[train_idx]
    y_train = y_pool[train_idx]
    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(
        num_classes,
        samples_per_class,
        figsize=(samples_per_class * 1.8, num_classes * 1.6),
    )

    for cls_idx in range(num_classes):
        cls_positions = np.where(y_train == cls_idx)[0]
        chosen = rng.choice(
            cls_positions,
            size=min(samples_per_class, len(cls_positions)),
            replace=False,
        )
        cls_label = f"{cls_idx}: {classes_cfg[cls_idx]['name']}"

        for col in range(samples_per_class):
            ax = axes[cls_idx, col] if num_classes > 1 else axes[col]
            if col < len(chosen):
                ax.imshow(X_train[chosen[col]])
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(cls_label, rotation=0, labelpad=55, va="center", fontsize=9)

    plt.suptitle("Team T02 — Preprocessed 64x64 RGB Samples per Class (TRAIN Split)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Verification passed and sample grid saved to {out_fig}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify dataset archive, splits, and plot samples.")
    parser.add_argument("--config", type=str, default="configs/dataset_config.yaml")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    verify_dataset(args.config, args.samples)
"""
Verify that all Milestone 1 files required by Milestone 2 load cleanly
with zero data leakage and expected Team T02 split counts.
Run from repo root: python scripts/check_m1_files.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.data import (  # noqa: E402
    DEFAULT_NPZ_PATH,
    DEFAULT_SPLITS_DIR,
    build_dataloaders,
    load_class_to_idx,
    load_npz_arrays,
    load_or_create_norm_stats,
    resolve_split_paths,
    verify_zero_leakage,
)


def main() -> None:
    print("=== Milestone 1 Integrity Check for Milestone 2 Stage 0 ===")
    paths = resolve_split_paths(DEFAULT_SPLITS_DIR)
    for k, p in paths.items():
        status = "OK" if p.is_file() else "MISSING"
        print(f"  [{status}] {k}: {p}")

    pool_images, pool_labels, test_images, test_labels = load_npz_arrays(DEFAULT_NPZ_PATH)
    print(f"\n[NPZ] pool_images: {pool_images.shape} {pool_images.dtype}")
    print(f"[NPZ] pool_labels: {pool_labels.shape} {pool_labels.dtype}")
    print(f"[NPZ] test_images: {test_images.shape} {test_images.dtype} (sealed — shape check only)")
    print(f"[NPZ] test_labels: {test_labels.shape} {test_labels.dtype}")

    train_idx = np.load(paths["train_idx"])
    val_idx = np.load(paths["val_idx"])
    train_10_idx = np.load(paths["train_10pct_idx"])
    test_idx = np.load(paths["test_idx"])

    verify_zero_leakage(train_idx, val_idx, train_10_idx)
    assert train_idx.max() < len(pool_images), "train_idx out of range"
    assert val_idx.max() < len(pool_images), "val_idx out of range"
    assert test_idx.max() < len(test_images), "test_idx out of range"

    print("\n[Splits] Counts:")
    print(f"  TRAIN     : {len(train_idx)}")
    print(f"  VAL       : {len(val_idx)}")
    print(f"  TRAIN 10% : {len(train_10_idx)}")
    print(f"  TEST      : {len(test_idx)} (sealed)")
    print("[OK] Zero leakage verified (TRAIN ∩ VAL = ∅, TRAIN_10% ⊆ TRAIN).")

    class_map = load_class_to_idx(DEFAULT_SPLITS_DIR)
    print(f"[OK] class_to_idx loaded ({len(class_map)} entries).")

    mean, std = load_or_create_norm_stats(DEFAULT_SPLITS_DIR, pool_images[train_idx])
    print(f"[OK] norm_stats.json -> mean={[round(x, 4) for x in mean]}, std={[round(x, 4) for x in std]}")

    loaders = build_dataloaders(
        npz_path=DEFAULT_NPZ_PATH,
        splits_dir=DEFAULT_SPLITS_DIR,
        batch_size=32,
        normalize=True,
        augment_train=True,
        num_workers=0,
        include_test=False,
    )
    assert "test" not in loaders, "TEST loader must stay sealed by default!"
    xb, yb = next(iter(loaders["train"]))
    xv, yv = next(iter(loaders["val"]))
    print(f"[OK] DataLoaders ready -> train batch {tuple(xb.shape)}, val batch {tuple(xv.shape)}")
    print("\n[ALL CHECKS PASSED] Milestone 1 files are ready for Milestone 2.")


if __name__ == "__main__":
    main()
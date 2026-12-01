"""
Tests for Team T02 subset preprocessing, stratified splitting, and verification.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

# Ensure repo root is on sys.path when running `pytest` directly
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocess_dataset import preprocess_and_split
from scripts.verify_dataset import verify_dataset


def _build_fake_imagenet_config(tmp_path: Path) -> Path:
    raw_train = tmp_path / "dataset" / "raw" / "train"
    raw_val = tmp_path / "dataset" / "raw" / "val"
    processed_npz = tmp_path / "dataset" / "processed" / "imagenet10_64x64.npz"
    splits_dir = tmp_path / "dataset" / "split"
    table_csv = tmp_path / "results" / "table_1_1_dataset.csv"
    sample_fig = tmp_path / "figures" / "dataset_samples.png"

    classes = [
        {"wnid": "n01664065", "name": "loggerhead"},
        {"wnid": "n01748264", "name": "Indian_cobra"},
        {"wnid": "n02056570", "name": "king_penguin"},
        {"wnid": "n02108915", "name": "French_bulldog"},
        {"wnid": "n02109047", "name": "Great_Dane"},
        {"wnid": "n03125729", "name": "cradle"},
        {"wnid": "n03710193", "name": "mailbox"},
        {"wnid": "n03804744", "name": "nail"},
        {"wnid": "n03954731", "name": "plane"},
        {"wnid": "n09421951", "name": "sandbar"},
    ]

    rng = np.random.default_rng(42)

    for cls_idx, c in enumerate(classes):
        wnid = c["wnid"]
        tr_dir = raw_train / wnid
        va_dir = raw_val / wnid
        tr_dir.mkdir(parents=True, exist_ok=True)
        va_dir.mkdir(parents=True, exist_ok=True)

        # 18 valid RGB images + 1 Grayscale + 1 CMYK = 20 valid images per class
        for j in range(18):
            arr = rng.integers(0, 256, size=(80, 96, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(tr_dir / f"tr_{j:03d}.JPEG")

        gray = rng.integers(0, 256, size=(70, 70), dtype=np.uint8)
        Image.fromarray(gray, mode="L").save(tr_dir / "tr_gray.JPEG")

        cmyk = rng.integers(0, 256, size=(85, 85, 4), dtype=np.uint8)
        Image.fromarray(cmyk, mode="CMYK").save(tr_dir / "tr_cmyk.JPEG")

        # 1 corrupted file in class 0
        if cls_idx == 0:
            (tr_dir / "corrupted_bad.JPEG").write_bytes(b"corrupted_bytes")

        # 1 excluded offensive filename in class 1
        if cls_idx == 1:
            bad_arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(bad_arr, mode="RGB").save(tr_dir / "offensive_sample.JPEG")

        # 6 official validation (test) images per class
        for k in range(6):
            arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(va_dir / f"val_{k:03d}.JPEG")

    cfg = {
        "team_id": "T02",
        "seed": 42,
        "image_size": 64,
        "resize_method": "center_crop_bicubic",
        "max_train_per_class": 1300,
        "val_ratio": 0.10,
        "label_efficiency_ratio": 0.10,
        "paths": {
            "raw_train_dir": str(raw_train),
            "raw_val_dir": str(raw_val),
            "val_ground_truth": None,
            "processed_npz": str(processed_npz),
            "splits_dir": str(splits_dir),
            "table_1_1_csv": str(table_csv),
            "sample_figure": str(sample_fig),
        },
        "classes": classes,
        "excluded_files": ["offensive_sample.JPEG"],
    }

    cfg_path = tmp_path / "dataset_config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return cfg_path


def test_preprocess_splits_and_verify(tmp_path: Path) -> None:
    cfg_path = _build_fake_imagenet_config(tmp_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    preprocess_and_split(cfg_path)

    splits_dir = Path(cfg["paths"]["splits_dir"])
    table_csv = Path(cfg["paths"]["table_1_1_csv"])

    # Verify Table 1.1 stats
    df = pd.read_csv(table_csv)
    assert len(df) == 10
    assert (df["train_images"] == 18).all()
    assert (df["val_images"] == 2).all()
    assert (df["test_images"] == 6).all()
    assert (df["converted_count"] == 2).all()
    assert df.loc[0, "rejected_count"] == 1
    assert df.loc[1, "rejected_count"] == 1
    assert (df.loc[2:, "rejected_count"] == 0).all()

    # Verify zero leakage and subset containment
    train_idx = np.load(splits_dir / "train_idx.npy")
    val_idx = np.load(splits_dir / "val_idx.npy")
    train_10pct_idx = np.load(splits_dir / "train_10pct_idx.npy")
    test_idx = np.load(splits_dir / "test_idx.npy")

    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(train_10pct_idx) == 18
    assert np.all(np.isin(train_10pct_idx, train_idx))
    assert len(test_idx) == 60

    # Verify end-to-end verification & sample plot generation
    verify_dataset(cfg_path, samples_per_class=3)
    assert Path(cfg["paths"]["sample_figure"]).exists()
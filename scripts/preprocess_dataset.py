"""
Preprocess Team T02's ImageNet-10 subset and generate stratified splits.
1. Verifies raw images, removes corrupted/excluded files, converts non-RGB modes
   (Grayscale, CMYK, RGBA, P) to RGB, and resizes to 64x64.
2. Saves all processed images into a single compressed archive:
   dataset/processed/imagenet10_64x64.npz
3. Creates deterministic stratified split index files inside dataset/split/:
   - train_idx.npy (90% of train pool)
   - val_idx.npy (10% of train pool)
   - train_10pct_idx.npy (10% stratified subset of TRAIN for label efficiency)
   - test_idx.npy (official ILSVRC-2012 validation images, 50 per class)
4. Logs Table 1.1 statistics to results/table_1_1_dataset.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from tqdm import tqdm


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def process_single_image(
    img_path: Path,
    image_size: int = 64,
    resize_method: str = "center_crop_bicubic",
) -> Tuple[Optional[np.ndarray], str, Optional[str]]:
    """
    Verify, convert to RGB, and resize a single image.
    Returns (rgb_uint8_array_or_None, status, detail).
    """
    try:
        with Image.open(img_path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return None, "rejected", f"corrupted_or_unreadable ({type(exc).__name__})"

    try:
        with Image.open(img_path) as img:
            orig_mode = img.mode
            status = "ok"
            detail = "RGB"

            if orig_mode != "RGB":
                img = img.convert("RGB")
                status = "converted"
                detail = f"{orig_mode}->RGB"

            if resize_method == "center_crop_bicubic":
                w, h = img.size
                min_side = min(w, h)
                left = (w - min_side) // 2
                top = (h - min_side) // 2
                img = img.crop((left, top, left + min_side, top + min_side))
                img = img.resize((image_size, image_size), Image.Resampling.BICUBIC)
            elif resize_method == "direct_bicubic":
                img = img.resize((image_size, image_size), Image.Resampling.BICUBIC)
            else:
                raise ValueError(f"Unsupported resize_method: {resize_method}")

            arr = np.asarray(img, dtype=np.uint8)
            if arr.shape != (image_size, image_size, 3):
                return None, "rejected", f"unexpected_shape_{arr.shape}"

            return arr, status, detail
    except Exception as exc:
        return None, "rejected", f"processing_error ({type(exc).__name__})"


def collect_class_files(
    base_dir: Path,
    wnids: List[str],
    ground_truth_file: Optional[Path] = None,
) -> Dict[str, List[Path]]:
    """
    Collect image paths per WordNet ID from subfolders or a ground-truth list.
    """
    files_by_wnid: Dict[str, List[Path]] = {w: [] for w in wnids}
    wnid_set = set(wnids)

    if ground_truth_file is not None and ground_truth_file.exists():
        if ground_truth_file.suffix.lower() == ".csv":
            df = pd.read_csv(ground_truth_file)
            for _, row in df.iterrows():
                wnid = str(row.iloc[1]).strip()
                if wnid in wnid_set:
                    p = base_dir / str(row.iloc[0]).strip()
                    if p.exists():
                        files_by_wnid[wnid].append(p)
        else:
            with open(ground_truth_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2 and parts[1] in wnid_set:
                        p = base_dir / parts[0]
                        if p.exists():
                            files_by_wnid[parts[1]].append(p)
    else:
        for wnid in wnids:
            class_dir = base_dir / wnid
            if class_dir.is_dir():
                files_by_wnid[wnid] = sorted(
                    [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
                )

    for wnid in wnids:
        files_by_wnid[wnid] = sorted(files_by_wnid[wnid])
    return files_by_wnid


def preprocess_and_split(config_path: str | Path) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    image_size = int(cfg["image_size"])
    resize_method = str(cfg["resize_method"])
    max_train = int(cfg.get("max_train_per_class", 1300))
    val_ratio = float(cfg["val_ratio"])
    label_eff_ratio = float(cfg["label_efficiency_ratio"])
    excluded_names: Set[str] = set(cfg.get("excluded_files") or [])

    raw_train_dir = Path(cfg["paths"]["raw_train_dir"])
    raw_val_dir = Path(cfg["paths"]["raw_val_dir"])
    gt_path = Path(cfg["paths"]["val_ground_truth"]) if cfg["paths"].get("val_ground_truth") else None

    processed_npz = Path(cfg["paths"]["processed_npz"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    table_csv = Path(cfg["paths"]["table_1_1_csv"])

    processed_npz.parent.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    table_csv.parent.mkdir(parents=True, exist_ok=True)

    classes_cfg = cfg["classes"]
    wnids = [c["wnid"] for c in classes_cfg]
    wnid_to_idx = {c["wnid"]: idx for idx, c in enumerate(classes_cfg)}

    train_files = collect_class_files(raw_train_dir, wnids)
    test_files = collect_class_files(raw_val_dir, wnids, ground_truth_file=gt_path)

    train_pool_imgs: List[np.ndarray] = []
    train_pool_lbls: List[int] = []
    test_imgs: List[np.ndarray] = []
    test_lbls: List[int] = []

    per_class_meta = []

    for c in classes_cfg:
        wnid = c["wnid"]
        name = c["name"]
        cls_idx = wnid_to_idx[wnid]

        converted_reasons: Dict[str, int] = {}
        rejected_reasons: Dict[str, int] = {}

        for p in tqdm(train_files[wnid][:max_train], desc=f"TrainPool {wnid}", leave=False):
            if p.name in excluded_names:
                rejected_reasons["excluded_offensive"] = rejected_reasons.get("excluded_offensive", 0) + 1
                continue
            arr, status, detail = process_single_image(p, image_size, resize_method)
            if status == "rejected" or arr is None:
                rejected_reasons[detail or "unknown"] = rejected_reasons.get(detail or "unknown", 0) + 1
                continue
            if status == "converted" and detail:
                converted_reasons[detail] = converted_reasons.get(detail, 0) + 1
            train_pool_imgs.append(arr)
            train_pool_lbls.append(cls_idx)

        for p in tqdm(test_files[wnid], desc=f"OfficialTest {wnid}", leave=False):
            if p.name in excluded_names:
                rejected_reasons["excluded_offensive"] = rejected_reasons.get("excluded_offensive", 0) + 1
                continue
            arr, status, detail = process_single_image(p, image_size, resize_method)
            if status == "rejected" or arr is None:
                rejected_reasons[detail or "unknown"] = rejected_reasons.get(detail or "unknown", 0) + 1
                continue
            if status == "converted" and detail:
                converted_reasons[detail] = converted_reasons.get(detail, 0) + 1
            test_imgs.append(arr)
            test_lbls.append(cls_idx)

        per_class_meta.append(
            {
                "class_idx": cls_idx,
                "wnid": wnid,
                "class_name": name,
                "converted_count": sum(converted_reasons.values()),
                "converted_details": json.dumps(converted_reasons) if converted_reasons else "None",
                "rejected_count": sum(rejected_reasons.values()),
                "rejected_details": json.dumps(rejected_reasons) if rejected_reasons else "None",
            }
        )

    X_pool = (
        np.stack(train_pool_imgs, axis=0)
        if train_pool_imgs
        else np.empty((0, image_size, image_size, 3), dtype=np.uint8)
    )
    y_pool = np.array(train_pool_lbls, dtype=np.int64)

    X_test = (
        np.stack(test_imgs, axis=0)
        if test_imgs
        else np.empty((0, image_size, image_size, 3), dtype=np.uint8)
    )
    y_test = np.array(test_lbls, dtype=np.int64)

    # Save single compressed .npz archive
    np.savez_compressed(
        processed_npz,
        train_pool_images=X_pool,
        train_pool_labels=y_pool,
        test_images=X_test,
        test_labels=y_test,
    )

    # Stratified splits: 90% TRAIN / 10% VAL, plus 10% labeled subset from TRAIN
    pool_indices = np.arange(len(y_pool), dtype=np.int64)
    train_idx, val_idx = train_test_split(
        pool_indices,
        test_size=val_ratio,
        stratify=y_pool,
        random_state=seed,
    )
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)

    train_10pct_idx, _ = train_test_split(
        train_idx,
        train_size=label_eff_ratio,
        stratify=y_pool[train_idx],
        random_state=seed,
    )
    train_10pct_idx = np.sort(train_10pct_idx)
    test_idx = np.arange(len(y_test), dtype=np.int64)

    np.save(splits_dir / "train_idx.npy", train_idx)
    np.save(splits_dir / "val_idx.npy", val_idx)
    np.save(splits_dir / "train_10pct_idx.npy", train_10pct_idx)
    np.save(splits_dir / "test_idx.npy", test_idx)

    # Build complete Table 1.1 CSV
    train_counts = pd.Series(y_pool[train_idx]).value_counts().to_dict()
    val_counts = pd.Series(y_pool[val_idx]).value_counts().to_dict()
    train10_counts = pd.Series(y_pool[train_10pct_idx]).value_counts().to_dict()
    test_counts = pd.Series(y_test[test_idx]).value_counts().to_dict()

    stats_rows = []
    for row in per_class_meta:
        i = row["class_idx"]
        stats_rows.append(
            {
                "label": i,
                "wnid": row["wnid"],
                "class_name": row["class_name"],
                "train_images": int(train_counts.get(i, 0)),
                "val_images": int(val_counts.get(i, 0)),
                "train_10pct_images": int(train10_counts.get(i, 0)),
                "test_images": int(test_counts.get(i, 0)),
                "converted_count": row["converted_count"],
                "converted_details": row["converted_details"],
                "rejected_count": row["rejected_count"],
                "rejected_details": row["rejected_details"],
            }
        )

    pd.DataFrame(stats_rows).to_csv(table_csv, index=False)
    print(f"[OK] Saved processed dataset to {processed_npz}")
    print(
        f"[OK] Splits saved to {splits_dir}: "
        f"train={len(train_idx)}, val={len(val_idx)}, "
        f"train_10pct={len(train_10pct_idx)}, test={len(test_idx)}"
    )
    print(f"[OK] Saved Table 1.1 to {table_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess ImageNet-10 subset and generate splits.")
    parser.add_argument("--config", type=str, default="configs/dataset_config.yaml")
    args = parser.parse_args()
    preprocess_and_split(args.config)
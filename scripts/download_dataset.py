"""
Download / Extract Team T02's 10 ImageNet-1k classes into dataset/raw/.
Supports:
  1) Streaming directly from Hugging Face (`ILSVRC/imagenet-1k`) without downloading
     the full 150 GB dataset (requires accepting terms on Hugging Face & `huggingface-cli login`).
  2) Copying/extracting from a local or Kaggle/Drive ILSVRC-2012 mirror directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List

import yaml
from tqdm import tqdm


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_from_local_mirror(
    source_root: Path,
    raw_train_dir: Path,
    raw_val_dir: Path,
    wnids: List[str],
    max_train_per_class: int = 1300,
) -> None:
    """
    Copy only the 10 assigned class folders from an existing ILSVRC-2012 directory
    (e.g., attached Kaggle dataset or mounted Google Drive).
    """
    src_train = source_root / "train"
    src_val = source_root / "val"

    for wnid in wnids:
        # Copy train class folder
        in_tr = src_train / wnid
        out_tr = raw_train_dir / wnid
        out_tr.mkdir(parents=True, exist_ok=True)
        if in_tr.is_dir():
            files = sorted([p for p in in_tr.iterdir() if p.is_file()])[:max_train_per_class]
            for p in tqdm(files, desc=f"Copy train/{wnid}", leave=False):
                shutil.copy2(p, out_tr / p.name)
        else:
            print(f"[WARN] Missing source folder: {in_tr}")

        # Copy official val (test) class folder if structured by wnid
        in_va = src_val / wnid
        out_va = raw_val_dir / wnid
        out_va.mkdir(parents=True, exist_ok=True)
        if in_va.is_dir():
            files = sorted([p for p in in_va.iterdir() if p.is_file()])
            for p in tqdm(files, desc=f"Copy val/{wnid}", leave=False):
                shutil.copy2(p, out_va / p.name)


def download_from_huggingface(
    raw_train_dir: Path,
    raw_val_dir: Path,
    wnids: List[str],
    max_train_per_class: int = 1300,
) -> None:
    """
    Stream ILSVRC/imagenet-1k from Hugging Face and save only images belonging
    to Team T02's 10 WordNet IDs.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install Hugging Face datasets first: pip install datasets huggingface_hub"
        ) from exc

    wnid_set = set(wnids)

    for split_hf, out_base, limit in [
        ("train", raw_train_dir, max_train_per_class),
        ("validation", raw_val_dir, 50),
    ]:
        ds = load_dataset("ILSVRC/imagenet-1k", split=split_hf, streaming=True)
        label_feature = ds.features["label"]
        counts: Dict[str, int] = {w: 0 for w in wnids}

        for wnid in wnids:
            (out_base / wnid).mkdir(parents=True, exist_ok=True)

        pbar = tqdm(desc=f"Streaming HF {split_hf}", unit="img")
        for sample in ds:
            pbar.update(1)
            wnid = label_feature.int2str(sample["label"])
            if wnid not in wnid_set or counts[wnid] >= limit:
                continue

            img = sample["image"]
            save_path = out_base / wnid / f"{wnid}_{counts[wnid]:04d}.JPEG"
            img.save(save_path, format="JPEG", quality=95)
            counts[wnid] += 1

            if all(counts[w] >= limit for w in wnids):
                break
        pbar.close()
        print(f"[OK] Finished {split_hf}: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/extract Team T02 ImageNet-10 raw files.")
    parser.add_argument("--config", type=str, default="configs/dataset_config.yaml")
    parser.add_argument(
        "--source",
        type=str,
        choices=["local", "huggingface"],
        default="local",
        help="Use 'local' for Kaggle/Drive mirror path, or 'huggingface' for streaming.",
    )
    parser.add_argument(
        "--mirror-dir",
        type=str,
        default=None,
        help="Path to full ImageNet directory when --source local is used.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    wnids = [c["wnid"] for c in cfg["classes"]]
    raw_train_dir = Path(cfg["paths"]["raw_train_dir"])
    raw_val_dir = Path(cfg["paths"]["raw_val_dir"])
    max_train = int(cfg.get("max_train_per_class", 1300))

    if args.source == "local":
        if not args.mirror_dir:
            raise ValueError("Provide --mirror-dir when using --source local")
        extract_from_local_mirror(Path(args.mirror_dir), raw_train_dir, raw_val_dir, wnids, max_train)
    else:
        download_from_huggingface(raw_train_dir, raw_val_dir, wnids, max_train)

    print("[DONE] Raw subset ready in dataset/raw/")


if __name__ == "__main__":
    main()
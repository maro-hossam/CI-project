# Team T02 — Milestone 2 Shared Code & Evaluation Toolkit

Everything in `src/common/` and `src/eval/` runs from a fresh Colab notebook using Milestone 1 files with zero path changes.

## 0. Setup (Fresh Colab Notebook)
```python
# 1) Clone / pull repo on main (or m2-marwan-stage0 before merge)
# 2) Install evaluation backend (single official FID library for Milestone 2)
!pip install -q pytorch-fid scikit-learn matplotlib pandas tqdm

# 3) Copy the processed dataset from Google Drive into the repo root
import os, shutil
from pathlib import Path

Path("dataset/processed").mkdir(parents=True, exist_ok=True)
drive_npz = "/content/drive/MyDrive/CI_Project/dataset/processed/imagenet10_64x64.npz"
if not os.path.exists("dataset/processed/imagenet10_64x64.npz"):
    shutil.copy2(drive_npz, "dataset/processed/imagenet10_64x64.npz")
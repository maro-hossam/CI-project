# CSE473: Learning ImageNet Representations with VAEs and GANs (Team T02)

Course project for **CSE473: Computational Intelligence** (Fall 2026 — Mechatronics Engineering, Ain Shams University).

We train a Convolutional Variational Autoencoder (VAE) from scratch on **Team T02's** assigned 10-class subset of ImageNet-1k (`64x64` RGB), analyze its latent space, and evaluate its encoder against supervised baselines and VAE-GAN models.

---

## Assigned Classes (Team T02)

| Label | WordNet ID | Class Name |
| :---: | :---: | :--- |
| 0 | `n01664065` | loggerhead |
| 1 | `n01748264` | Indian cobra |
| 2 | `n02056570` | king penguin |
| 3 | `n02108915` | French bulldog |
| 4 | `n02109047` | Great Dane |
| 5 | `n03125729` | cradle |
| 6 | `n03710193` | mailbox |
| 7 | `n03804744` | nail |
| 8 | `n03954731` | plane |
| 9 | `n09421951` | sandbar |

---

## Folder Structure

- `configs/` — Configuration files (Team T02 classes, paths, excluded files, random seeds).
- `dataset/raw/` — Raw ImageNet-1k images (ignored by Git).
- `dataset/processed/` — Single compressed dataset array `imagenet10_64x64.npz` (ignored by Git).
- `dataset/splits/` — Train/Val/Test split index files (`.npy`) and `class_mapping.json`.
- `src/` — Python scripts for dataset building, models, training, and evaluation.
- `tests/` — Automated tests (`pytest`).
- `checkpoints/` — Saved model weights (stored on Google Drive, ignored by Git).
- `results/` — Run logs (`results/runs/`), CSV tables, `predictions.md`, and `checkpoints.csv`.
- `figures/` — Plots and visual results for the report.
- `notebooks/` — Google Colab and Jupyter notebooks.
- `report/` — Final Milestone 1 & 2 PDF reports.

---

## Setup

Install the required Python packages:

```bash
pip install -r requirements.txt
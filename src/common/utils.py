"""
Shared utilities for Team T02 (Milestone 2):
- Reproducible seeding
- Wall-clock timer
- Peak GPU memory tracking (safe on CPU)
- Top-1 accuracy and Macro-F1 computation
- SHA-256 file hashing for checkpoints
"""

from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path
from typing import Dict, Sequence, Union

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class Timer:
    """Context manager / helper to measure elapsed wall-clock time in seconds."""

    def __init__(self) -> None:
        self._start: float | None = None
        self.elapsed_sec: float = 0.0

    def start(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start = time.perf_counter()

    def stop(self) -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if self._start is None:
            return self.elapsed_sec
        self.elapsed_sec = time.perf_counter() - self._start
        self._start = None
        return self.elapsed_sec

    def __enter__(self) -> "Timer":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def reset_peak_gpu_memory() -> None:
    """Reset CUDA peak memory tracker if a GPU is available."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_gpu_memory_mb() -> float:
    """Return peak allocated GPU memory in MB (0.0 on CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))


def compute_classification_metrics(
    y_true: Union[np.ndarray, torch.Tensor, Sequence[int]],
    y_pred: Union[np.ndarray, torch.Tensor, Sequence[int]],
) -> Dict[str, float]:
    """Compute Top-1 accuracy and Macro-F1 (0.0 to 1.0)."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    return {
        "top1_acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters (trainable by default)."""
    if trainable_only:
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in model.parameters()))


def sha256_file(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of any file (streams in 1 MB chunks)."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for hashing: {path}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
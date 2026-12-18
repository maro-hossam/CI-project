"""
Standardized JSON run-record writer for Team T02 (Milestone 2).
Every training/evaluation run — including failed ones — must call save_run_record()
so all report tables can be generated automatically from results/runs/.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from .utils import sha256_file

VALID_STATUSES = {"completed", "failed", "aborted", "running"}


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _make_json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def save_run_record(
    run_id: str,
    study: str,
    author: str,
    model_name: str,
    config: Dict[str, Any],
    seed: int,
    metrics: Dict[str, Any],
    elapsed_sec: float,
    status: str = "completed",
    peak_gpu_mb: float = 0.0,
    checkpoint_path: Optional[str | Path] = None,
    error_message: Optional[str] = None,
    history: Optional[Dict[str, list]] = None,
    notes: str = "",
    runs_dir: str | Path = "results/runs",
) -> Path:
    """
    Write a standardized JSON record to results/runs/<run_id>.json.

    Args:
        run_id: Unique filename-safe identifier (e.g., "s1_resnet_t1_s42").
        study: One of e.g. "step1_classifiers", "step2_optimisers",
               "step3_gaussians", "step4_discriminator", "step5_usefulness".
        author: Team member name (e.g., "Adham", "Yousry", "Alwy", "Ashraf").
        model_name: Model or experiment identifier.
        config: Hyperparameters and experimental settings dict.
        seed: Random seed used for this run.
        metrics: Evaluation metrics dict (VAL metrics, TEST only if final model).
        elapsed_sec: Total wall-clock time in seconds.
        status: One of {"completed", "failed", "aborted", "running"}.
        peak_gpu_mb: Peak GPU memory in MB (from get_peak_gpu_memory_mb()).
        checkpoint_path: Optional path to .pth file (SHA-256 computed automatically if exists).
        error_message: Failure reason / exception string for failed runs.
        history: Optional per-step or per-epoch curve lists for plotting.
        notes: Optional human-readable notes.
        runs_dir: Output directory (defaults to results/runs).
    """
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {VALID_STATUSES}, got '{status}'")

    out_dir = Path(runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_sha256: Optional[str] = None
    ckpt_str: Optional[str] = None
    if checkpoint_path is not None:
        ckpt_p = Path(checkpoint_path)
        ckpt_str = str(ckpt_p)
        if ckpt_p.is_file():
            ckpt_sha256 = sha256_file(ckpt_p)

    record: Dict[str, Any] = {
        "run_id": run_id,
        "study": study,
        "author": author,
        "model_name": model_name,
        "status": status,
        "seed": int(seed),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "elapsed_sec": round(float(elapsed_sec), 4),
        "peak_gpu_mb": round(float(peak_gpu_mb), 2),
        "config": _make_json_safe(config),
        "metrics": _make_json_safe(metrics),
        "checkpoint": {
            "path": ckpt_str,
            "sha256": ckpt_sha256,
        },
        "error_message": error_message,
        "notes": notes,
    }
    if history is not None:
        record["history"] = _make_json_safe(history)

    out_path = out_dir / f"{run_id}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return out_path


def load_all_run_records(
    runs_dir: str | Path = "results/runs",
    study: Optional[str] = None,
) -> list[Dict[str, Any]]:
    """Load all JSON records from results/runs/, optionally filtered by study."""
    out_dir = Path(runs_dir)
    if not out_dir.exists():
        return []
    records = []
    for path in sorted(out_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if study is None or rec.get("study") == study:
            records.append(rec)
    return records
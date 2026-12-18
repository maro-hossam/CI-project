"""
Shared step-based training engine for Team T02 (Milestone 2).
Implements:
  - EarlyStopping on VAL (default: max macro-F1)
  - Fixed max_steps training loop (counts optimizer steps, NOT epochs)
  - Automatic steps-to-90%-of-best-VAL-accuracy metric (Step 2)
  - Single-use guarded TEST evaluation helper
  - Automatic JSON run-record logging (including failed runs)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .run_record import save_run_record
from .utils import (
    Timer,
    compute_classification_metrics,
    count_parameters,
    get_peak_gpu_memory_mb,
    reset_peak_gpu_memory,
    set_seed,
)

# Shared default step budget constants (teams override in config only if agreed by all)
DEFAULT_MAX_STEPS = 5000
DEFAULT_EVAL_EVERY_STEPS = 100
DEFAULT_EARLY_STOP_PATIENCE = 10  # in evaluation intervals (e.g., 10 * 100 = 1000 steps)


class EarlyStopping:
    """Monitors a VAL metric, caches best weights on CPU, and signals when to stop."""

    def __init__(
        self,
        patience: int = DEFAULT_EARLY_STOP_PATIENCE,
        min_delta: float = 1e-4,
        mode: str = "max",
    ) -> None:
        if mode not in {"max", "min"}:
            raise ValueError(f"mode must be 'max' or 'min', got '{mode}'")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode

        self.best_value: float = -float("inf") if mode == "max" else float("inf")
        self.best_step: int = 0
        self.best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        self.num_bad_evals: int = 0
        self.should_stop: bool = False

    def _is_improvement(self, value: float) -> bool:
        if self.mode == "max":
            return value > self.best_value + self.min_delta
        return value < self.best_value - self.min_delta

    def step(self, value: float, step_num: int, model: nn.Module) -> bool:
        """Update tracker; returns True if this evaluation is a new best."""
        if np.isnan(value) or np.isinf(value):
            self.num_bad_evals += 1
            if self.num_bad_evals >= self.patience:
                self.should_stop = True
            return False

        if self._is_improvement(value):
            self.best_value = float(value)
            self.best_step = int(step_num)
            self.best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            self.num_bad_evals = 0
            return True

        self.num_bad_evals += 1
        if self.num_bad_evals >= self.patience:
            self.should_stop = True
        return False

    def restore_best(self, model: nn.Module, device: Optional[torch.device] = None) -> None:
        if self.best_state_dict is not None:
            state = self.best_state_dict
            if device is not None:
                state = {k: v.to(device) for k, v in state.items()}
            model.load_state_dict(state)


def compute_steps_to_fraction(
    metric_history: list[float],
    step_history: list[int],
    fraction: float = 0.90,
) -> Optional[int]:
    """Return the first recorded step where metric >= fraction * best_metric."""
    if not metric_history or not step_history:
        return None
    best_val = max(metric_history)
    if best_val <= 0:
        return None
    target = fraction * best_val
    for step_num, val in zip(step_history, metric_history):
        if val >= target:
            return int(step_num)
    return None


def _infinite_batches(loader: DataLoader) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evaluate classifier on a DataLoader (returns loss, top1_acc, macro_f1, preds)."""
    if device is None:
        device = next(model.parameters()).device
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_preds = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_targets.append(y.detach().cpu().numpy())
        all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())

    if was_training:
        model.train()

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    cls_metrics = compute_classification_metrics(y_true, y_pred)

    return {
        "loss": float(total_loss / max(total_samples, 1)),
        "top1_acc": cls_metrics["top1_acc"],
        "macro_f1": cls_metrics["macro_f1"],
        "y_true": y_true,
        "y_pred": y_pred,
    }


@torch.no_grad()
def evaluate_test_once(
    model: nn.Module,
    test_loader: DataLoader,
    confirm_final: bool = False,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Guarded single-use TEST evaluator.
    Requires confirm_final=True to enforce the rule that TEST is opened ONCE per final model.
    """
    if not confirm_final:
        raise ValueError(
            "Refusing to evaluate on TEST without confirm_final=True. "
            "TEST must only be opened ONCE for the final selected model of each study."
        )
    return evaluate_classifier(model, test_loader, criterion=criterion, device=device)


def train_classifier_by_steps(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    run_id: str,
    study: str,
    author: str,
    model_name: str,
    config: Dict[str, Any],
    seed: int = 42,
    max_steps: int = DEFAULT_MAX_STEPS,
    eval_every_steps: int = DEFAULT_EVAL_EVERY_STEPS,
    patience: int = DEFAULT_EARLY_STOP_PATIENCE,
    monitor: str = "val_macro_f1",
    criterion: Optional[nn.Module] = None,
    scheduler: Optional[Any] = None,
    scheduler_on_metric: bool = False,
    grad_clip_norm: Optional[float] = None,
    checkpoint_path: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
    runs_dir: str | Path = "results/runs",
    save_record: bool = True,
    notes: str = "",
) -> Dict[str, Any]:
    """
    Train any classifier for a fixed number of optimizer steps with VAL early stopping.
    Automatically saves a JSON run record (even on failure/NaN) and best checkpoint.
    """
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    mode = "min" if "loss" in monitor else "max"
    early_stopper = EarlyStopping(patience=patience, mode=mode)

    history: Dict[str, list] = {
        "step": [],
        "train_loss": [],
        "val_loss": [],
        "val_top1_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }
    best_val_snapshot: Dict[str, float] = {}
    num_params = count_parameters(model, trainable_only=True)

    reset_peak_gpu_memory()
    timer = Timer()
    timer.start()

    global_step = 0
    interval_loss_sum = 0.0
    interval_batches = 0
    train_iter = _infinite_batches(train_loader)
    status = "completed"
    error_message: Optional[str] = None

    try:
        while global_step < max_steps:
            model.train()
            x, y = next(train_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss ({loss.item()}) at step {global_step + 1}.")

            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            if scheduler is not None and not scheduler_on_metric:
                scheduler.step()

            global_step += 1
            interval_loss_sum += float(loss.item())
            interval_batches += 1

            should_eval = (global_step % eval_every_steps == 0) or (global_step == max_steps)
            if should_eval:
                avg_train_loss = interval_loss_sum / max(interval_batches, 1)
                interval_loss_sum = 0.0
                interval_batches = 0

                val_res = evaluate_classifier(model, val_loader, criterion=criterion, device=device)
                current_lr = float(optimizer.param_groups[0]["lr"])

                history["step"].append(global_step)
                history["train_loss"].append(round(avg_train_loss, 6))
                history["val_loss"].append(round(val_res["loss"], 6))
                history["val_top1_acc"].append(round(val_res["top1_acc"], 6))
                history["val_macro_f1"].append(round(val_res["macro_f1"], 6))
                history["lr"].append(current_lr)

                monitored_val = (
                    val_res["loss"] if monitor == "val_loss"
                    else val_res["top1_acc"] if monitor == "val_top1_acc"
                    else val_res["macro_f1"]
                )
                if scheduler is not None and scheduler_on_metric:
                    scheduler.step(monitored_val)

                is_best = early_stopper.step(monitored_val, global_step, model)
                if is_best:
                    best_val_snapshot = {
                        "best_val_loss": val_res["loss"],
                        "best_val_top1_acc": val_res["top1_acc"],
                        "best_val_macro_f1": val_res["macro_f1"],
                        "best_step": float(global_step),
                    }

                if early_stopper.should_stop:
                    break

        early_stopper.restore_best(model, device=device)
        if checkpoint_path is not None:
            ckpt_p = Path(checkpoint_path)
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_p)

    except Exception as exc:
        status = "failed"
        error_message = f"{type(exc).__name__}: {exc}"
        elapsed_sec = timer.stop()
        peak_gpu_mb = get_peak_gpu_memory_mb()
        if save_record:
            save_run_record(
                run_id=run_id,
                study=study,
                author=author,
                model_name=model_name,
                config={**config, "max_steps": max_steps, "eval_every_steps": eval_every_steps},
                seed=seed,
                metrics={
                    **best_val_snapshot,
                    "total_steps": global_step,
                    "num_params": num_params,
                },
                elapsed_sec=elapsed_sec,
                status=status,
                peak_gpu_mb=peak_gpu_mb,
                checkpoint_path=None,
                error_message=error_message,
                history=history,
                notes=notes,
                runs_dir=runs_dir,
            )
        raise

    elapsed_sec = timer.stop()
    peak_gpu_mb = get_peak_gpu_memory_mb()
    steps_to_90 = compute_steps_to_fraction(
        history["val_top1_acc"], history["step"], fraction=0.90
    )

    metrics = {
        "val_loss": best_val_snapshot.get("best_val_loss"),
        "val_top1_acc": best_val_snapshot.get("best_val_top1_acc"),
        "val_macro_f1": best_val_snapshot.get("best_val_macro_f1"),
        "best_step": int(best_val_snapshot.get("best_step", 0)),
        "total_steps": int(global_step),
        "early_stopped": bool(early_stopper.should_stop),
        "steps_to_90pct_best_val_acc": steps_to_90,
        "num_params": int(num_params),
        "best_observed_val_top1_acc": max(history["val_top1_acc"]) if history["val_top1_acc"] else None,
        "best_observed_val_macro_f1": max(history["val_macro_f1"]) if history["val_macro_f1"] else None,
    }

    record_path = None
    if save_record:
        record_path = save_run_record(
            run_id=run_id,
            study=study,
            author=author,
            model_name=model_name,
            config={
                **config,
                "max_steps": max_steps,
                "eval_every_steps": eval_every_steps,
                "patience": patience,
                "monitor": monitor,
            },
            seed=seed,
            metrics=metrics,
            elapsed_sec=elapsed_sec,
            status=status,
            peak_gpu_mb=peak_gpu_mb,
            checkpoint_path=checkpoint_path,
            history=history,
            notes=notes,
            runs_dir=runs_dir,
        )

    return {
        "status": status,
        "metrics": metrics,
        "history": history,
        "elapsed_sec": elapsed_sec,
        "peak_gpu_mb": peak_gpu_mb,
        "record_path": record_path,
        "checkpoint_path": Path(checkpoint_path) if checkpoint_path is not None else None,
    }
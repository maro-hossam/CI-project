"""
Offline unit & integration tests for Milestone 2 Stage 0 (src/common + src/eval).
Run: python -m pytest tests/test_m2_stage0.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import (  # noqa: E402
    Timer,
    build_dataloaders,
    compute_classification_metrics,
    count_parameters,
    evaluate_test_once,
    load_all_run_records,
    save_run_record,
    set_seed,
    sha256_file,
    train_classifier_by_steps,
    verify_zero_leakage,
)
from src.eval import (  # noqa: E402
    classifier_agreement,
    copy_check,
    fid,
    plot_copy_check_grid,
    recon_error_per_pixel,
)


def _create_synthetic_dataset(tmp_path: Path):
    rng = np.random.default_rng(42)
    pool_imgs = rng.integers(0, 256, size=(40, 16, 16, 3), dtype=np.uint8)
    pool_lbls = np.array([i % 2 for i in range(40)], dtype=np.int64)
    test_imgs = rng.integers(0, 256, size=(10, 16, 16, 3), dtype=np.uint8)
    test_lbls = np.array([i % 2 for i in range(10)], dtype=np.int64)

    npz_path = tmp_path / "imagenet10_64x64.npz"
    np.savez_compressed(
        npz_path,
        train_pool_images=pool_imgs,
        train_pool_labels=pool_lbls,
        test_images=test_imgs,
        test_labels=test_lbls,
    )

    sdir = tmp_path / "split"
    sdir.mkdir()
    np.save(sdir / "train_idx.npy", np.arange(0, 30, dtype=np.int64))
    np.save(sdir / "val_idx.npy", np.arange(30, 40, dtype=np.int64))
    np.save(sdir / "train_10pct_idx.npy", np.array([0, 1, 2, 3], dtype=np.int64))
    np.save(sdir / "test_idx.npy", np.arange(0, 10, dtype=np.int64))
    with open(sdir / "class_to_idx.json", "w", encoding="utf-8") as f:
        json.dump({"class_a": 0, "class_b": 1}, f)

    return npz_path, sdir


def test_utils_and_run_record(tmp_path: Path):
    set_seed(123)
    with Timer() as t:
        _ = sum(range(1000))
    assert t.elapsed_sec >= 0.0

    m = compute_classification_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    assert m["top1_acc"] == pytest.approx(0.75)
    assert 0.0 <= m["macro_f1"] <= 1.0

    model = nn.Linear(4, 2)
    assert count_parameters(model) == 10

    dummy_ckpt = tmp_path / "w.pth"
    torch.save(model.state_dict(), dummy_ckpt)
    digest = sha256_file(dummy_ckpt)
    assert len(digest) == 64

    runs_dir = tmp_path / "runs"
    save_run_record(
        run_id="r_ok",
        study="step1_classifiers",
        author="Adham",
        model_name="linear",
        config={"lr": 1e-3},
        seed=42,
        metrics={"val_top1_acc": 0.8},
        elapsed_sec=1.2,
        status="completed",
        checkpoint_path=dummy_ckpt,
        runs_dir=runs_dir,
    )
    save_run_record(
        run_id="r_fail",
        study="step4_discriminator",
        author="Ashraf",
        model_name="ae_d",
        config={"lambda_adv": 0.5},
        seed=42,
        metrics={},
        elapsed_sec=0.5,
        status="failed",
        error_message="mode collapse",
        runs_dir=runs_dir,
    )
    loaded = load_all_run_records(runs_dir)
    assert len(loaded) == 2
    assert any(r["checkpoint"]["sha256"] == digest for r in loaded)
    assert len(load_all_run_records(runs_dir, study="step4_discriminator")) == 1


def test_dataloaders_and_leakage_guards(tmp_path: Path):
    npz_path, sdir = _create_synthetic_dataset(tmp_path)

    with pytest.raises(AssertionError):
        verify_zero_leakage(np.array([0, 1]), np.array([1, 2]), np.array([0]))

    loaders = build_dataloaders(
        npz_path=npz_path,
        splits_dir=sdir,
        batch_size=8,
        normalize=True,
        augment_train=True,
        num_workers=0,
        include_test=False,
    )
    assert "test" not in loaders
    assert (sdir / "norm_stats.json").is_file()
    xb, yb = next(iter(loaders["train"]))
    assert xb.shape == (8, 3, 16, 16)
    assert yb.shape == (8,)

    with pytest.warns(UserWarning, match="TEST loader requested"):
        loaders_t = build_dataloaders(
            npz_path=npz_path,
            splits_dir=sdir,
            batch_size=5,
            normalize=False,
            augment_train=False,
            num_workers=0,
            include_test=True,
        )
    assert "test" in loaders_t
    xt, _ = next(iter(loaders_t["test"]))
    assert float(xt.min()) >= 0.0 and float(xt.max()) <= 1.0


def test_step_training_and_test_once_guard(tmp_path: Path):
    npz_path, sdir = _create_synthetic_dataset(tmp_path)
    loaders = build_dataloaders(
        npz_path=npz_path,
        splits_dir=sdir,
        batch_size=6,
        normalize=True,
        augment_train=False,
        num_workers=0,
        include_test=True,
    )
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)

    res = train_classifier_by_steps(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        optimizer=opt,
        run_id="t_step_run",
        study="step1_classifiers",
        author="Test",
        model_name="tiny_linear",
        config={"lr": 0.05},
        seed=42,
        max_steps=10,
        eval_every_steps=5,
        patience=5,
        checkpoint_path=tmp_path / "ckpt.pth",
        runs_dir=tmp_path / "runs",
    )
    assert res["status"] == "completed"
    assert res["metrics"]["total_steps"] == 10
    assert (tmp_path / "runs" / "t_step_run.json").is_file()
    assert res["checkpoint_path"].is_file()
    assert res["metrics"]["steps_to_90pct_best_val_acc"] is not None

    with pytest.raises(ValueError, match="confirm_final=True"):
        evaluate_test_once(model, loaders["test"], confirm_final=False)

    test_res = evaluate_test_once(model, loaders["test"], confirm_final=True)
    assert 0.0 <= test_res["top1_acc"] <= 1.0


def test_eval_toolkit_dummy(tmp_path: Path):
    torch.manual_seed(0)
    real = torch.rand(12, 3, 16, 16)
    shifted = (real * 0.2 + 0.7).clamp(0.0, 1.0)

    class DummyExtractor(nn.Module):
        def forward(self, x):
            return torch.cat([x.mean(dim=(2, 3)), x.std(dim=(2, 3))], dim=1)

    fid_same = fid(real, real, batch_size=6, feature_extractor=DummyExtractor())
    fid_diff = fid(real, shifted, batch_size=6, feature_extractor=DummyExtractor())
    assert fid_same < 1e-4
    assert fid_diff > fid_same

    class FixedClassifier(nn.Module):
        def forward(self, x):
            logits = torch.zeros(x.shape[0], 3, device=x.device)
            logits[:, 1] = 10.0
            return logits

    agree = classifier_agreement(FixedClassifier(), real[:4], [1, 1, 0, 2], normalize=False)
    assert agree["agreement"] == pytest.approx(0.5)

    gen = real[:3].clone()
    cc = copy_check(gen, real, query_chunk_size=2, train_chunk_size=5)
    assert np.array_equal(cc["nearest_indices"], np.array([0, 1, 2]))
    assert cc["min_distance"] < 1e-5
    grid_path = plot_copy_check_grid(gen, real, cc, tmp_path / "copy.png", max_samples=3)
    assert grid_path.is_file()

    rec_zero = recon_error_per_pixel(nn.Identity(), real)
    assert rec_zero["mse_per_pixel"] == pytest.approx(0.0, abs=1e-7)

    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        recon_error_per_pixel(nn.Identity(), real * 2.0 - 1.0)
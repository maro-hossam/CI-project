"""
Shared evaluation toolkit for Team T02 (Milestone 2).
Official FID library: pytorch-fid (InceptionV3 2048-d pool3 features + Frechet distance).
Install once via: pip install pytorch-fid

Four core functions required by the team plan:
  1. fid(real, generated, ...)
  2. classifier_agreement(classifier, images, requested_labels, ...)
  3. copy_check(generated, train_images, ...)
  4. recon_error_per_pixel(model, val_images, ...)
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.common.data import DEFAULT_SPLITS_DIR, load_or_create_norm_stats

FID_BACKEND = "pytorch-fid"
RECOMMENDED_FID_SAMPLES = 5000

ImageSource = Union[torch.Tensor, np.ndarray, DataLoader]


def _infer_device(module: nn.Module) -> torch.device:
    """Return module's device, falling back to CPU for parameter-free modules."""
    param = next(module.parameters(), None)
    if param is not None:
        return param.device
    buf = next(module.buffers(), None)
    if buf is not None:
        return buf.device
    return torch.device("cpu")


def _as_nchw_float01(
    images: ImageSource,
    strict_range: bool = True,
) -> torch.Tensor:
    """
    Convert Tensor, NumPy array, or DataLoader into a CPU float32 tensor (N, 3, H, W) in [0, 1].
    """
    if isinstance(images, DataLoader):
        chunks = []
        for batch in images:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            chunks.append(x.detach().cpu())
        if not chunks:
            raise ValueError("Input DataLoader yielded zero batches.")
        tensor = torch.cat(chunks, dim=0)
    elif isinstance(images, np.ndarray):
        arr = images
        if arr.ndim != 4:
            raise ValueError(f"Expected 4D image array, got shape {arr.shape}")
        # Assume NHWC for NumPy if last dim is 3 (standard image layout)
        if arr.shape[-1] in (1, 3) and arr.shape[1] not in (1, 3):
            arr = np.transpose(arr, (0, 3, 1, 2))
        elif arr.shape[-1] == 3 and arr.shape[1] == 3:
            arr = np.transpose(arr, (0, 3, 1, 2))
        tensor = torch.from_numpy(arr.copy())
    elif isinstance(images, torch.Tensor):
        tensor = images.detach().cpu()
        if tensor.ndim != 4:
            raise ValueError(f"Expected 4D image tensor, got shape {tuple(tensor.shape)}")
        # Handle NHWC torch tensors if supplied accidentally
        if tensor.shape[1] not in (1, 3) and tensor.shape[-1] in (1, 3):
            tensor = tensor.permute(0, 3, 1, 2)
    else:
        raise TypeError(
            f"Unsupported image input type: {type(images).__name__}. "
            "Pass a torch.Tensor, np.ndarray, or DataLoader."
        )

    if tensor.dtype == torch.uint8:
        tensor = tensor.float() / 255.0
    else:
        tensor = tensor.float()

    if tensor.shape[1] == 1:
        tensor = tensor.repeat(1, 3, 1, 1)
    if tensor.shape[1] != 3:
        raise ValueError(f"Expected 3 RGB channels, got {tensor.shape[1]}.")

    if strict_range:
        vmin = float(tensor.min().item())
        vmax = float(tensor.max().item())
        if vmin < -1e-3 or vmax > 1.0 + 1e-3:
            raise ValueError(
                f"Expected images in [0.0, 1.0], got range [{vmin:.4f}, {vmax:.4f}]. "
                "Make sure to pass unnormalized images (normalize=False)."
            )
        tensor = tensor.clamp(0.0, 1.0)

    return tensor


def _sqrtm_compat(mat: np.ndarray) -> np.ndarray:
    """Call scipy.linalg.sqrtm cleanly across both old (with disp) and new SciPy."""
    from scipy import linalg

    try:
        out = linalg.sqrtm(mat, disp=False)
    except TypeError:
        out = linalg.sqrtm(mat)
    return out[0] if isinstance(out, tuple) else out


def _frechet_distance_fallback(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Standard Frechet distance formula via scipy.linalg.sqrtm (SciPy-version safe)."""
    mu1 = np.atleast_1d(mu1).astype(np.float64)
    mu2 = np.atleast_1d(mu2).astype(np.float64)
    sigma1 = np.atleast_2d(sigma1).astype(np.float64)
    sigma2 = np.atleast_2d(sigma2).astype(np.float64)

    diff = mu1 - mu2
    covmean = _sqrtm_compat(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = _sqrtm_compat((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


@torch.no_grad()
def _extract_features(
    images: torch.Tensor,
    extractor: nn.Module,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    extractor.eval()
    feats = []
    n = images.shape[0]
    for start in range(0, n, batch_size):
        batch = images[start : start + batch_size].to(device, non_blocking=True)
        out = extractor(batch)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.ndim == 4:
            if out.shape[2] != 1 or out.shape[3] != 1:
                out = F.adaptive_avg_pool2d(out, output_size=(1, 1))
            out = out.squeeze(3).squeeze(2)
        elif out.ndim > 2:
            out = out.flatten(1)
        feats.append(out.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(feats, axis=0)


def fid(
    real: ImageSource,
    generated: ImageSource,
    *,
    batch_size: int = 64,
    dims: int = 2048,
    device: Optional[torch.device] = None,
    feature_extractor: Optional[nn.Module] = None,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """
    Compute Fréchet Inception Distance (lower is better) using pytorch-fid.

    Note:
        Pretrained InceptionV3 weights are permitted inside this evaluation metric
        (never inside a training loss). Pass `feature_extractor` ONLY for offline
        unit tests on dummy data; real experiments must keep it as None.
    """
    real_t = _as_nchw_float01(real, strict_range=True)
    gen_t = _as_nchw_float01(generated, strict_range=True)

    if real_t.shape[0] < 2 or gen_t.shape[0] < 2:
        raise ValueError("FID requires at least 2 real and 2 generated images.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    calc_fn: Callable[..., float]
    if feature_extractor is None:
        try:
            from pytorch_fid.fid_score import calculate_frechet_distance
            from pytorch_fid.inception import InceptionV3
        except ImportError as exc:
            raise ImportError(
                "Official FID backend 'pytorch-fid' is not installed. "
                "Install it with: pip install pytorch-fid"
            ) from exc

        if gen_t.shape[0] < RECOMMENDED_FID_SAMPLES or real_t.shape[0] < RECOMMENDED_FID_SAMPLES:
            warnings.warn(
                f"FID computed with n_real={real_t.shape[0]}, n_gen={gen_t.shape[0]} "
                f"(recommended >= {RECOMMENDED_FID_SAMPLES} to reduce small-sample bias). "
                "Always state the exact sample counts in the report.",
                UserWarning,
                stacklevel=2,
            )

        if dims not in InceptionV3.BLOCK_INDEX_BY_DIM:
            raise ValueError(
                f"Unsupported dims={dims}. Valid options: {sorted(InceptionV3.BLOCK_INDEX_BY_DIM.keys())}"
            )
        block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
        extractor: nn.Module = InceptionV3(
            [block_idx], resize_input=True, normalize_input=True
        ).to(device)
        calc_fn = calculate_frechet_distance
        backend_name = FID_BACKEND
    else:
        extractor = feature_extractor.to(device)
        try:
            from pytorch_fid.fid_score import calculate_frechet_distance as calc_fn
        except ImportError:
            calc_fn = _frechet_distance_fallback
        backend_name = "custom_feature_extractor"

    real_feats = _extract_features(real_t, extractor, batch_size=batch_size, device=device)
    gen_feats = _extract_features(gen_t, extractor, batch_size=batch_size, device=device)

    mu_r = np.mean(real_feats, axis=0)
    sigma_r = np.atleast_2d(np.cov(real_feats, rowvar=False))
    mu_g = np.mean(gen_feats, axis=0)
    sigma_g = np.atleast_2d(np.cov(gen_feats, rowvar=False))

    try:
        score = float(calc_fn(mu_r, sigma_r, mu_g, sigma_g))
    except TypeError as exc:
        if "disp" in str(exc):
            score = float(_frechet_distance_fallback(mu_r, sigma_r, mu_g, sigma_g))
        else:
            raise

    if return_details:
        return {
            "fid": score,
            "backend": backend_name,
            "dims": int(real_feats.shape[1]),
            "n_real": int(real_t.shape[0]),
            "n_generated": int(gen_t.shape[0]),
        }
    return score


@torch.no_grad()
def classifier_agreement(
    classifier: nn.Module,
    images: ImageSource,
    requested_labels: Union[np.ndarray, torch.Tensor, Sequence[int]],
    *,
    normalize: bool = True,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Measure the fraction of generated images that `classifier` assigns to `requested_labels`.

    Set normalize=True (default) when `images` are in [0, 1] and `classifier` was trained
    with TRAIN-standardized inputs (via dataset/split/norm_stats.json).
    """
    imgs = _as_nchw_float01(images, strict_range=normalize)

    if isinstance(requested_labels, torch.Tensor):
        labels = requested_labels.detach().cpu().numpy().astype(np.int64).reshape(-1)
    else:
        labels = np.asarray(requested_labels, dtype=np.int64).reshape(-1)

    if imgs.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Length mismatch: {imgs.shape[0]} images vs {labels.shape[0]} requested_labels."
        )

    if normalize:
        if mean is None or std is None:
            mean, std = load_or_create_norm_stats(splits_dir)
        mean_t = torch.tensor(list(mean), dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(list(std), dtype=torch.float32).view(1, 3, 1, 1)
    else:
        mean_t, std_t = None, None

    if device is None:
        device = _infer_device(classifier)

    was_training = classifier.training
    classifier.eval()

    preds_list = []
    conf_list = []
    for start in range(0, imgs.shape[0], batch_size):
        batch = imgs[start : start + batch_size]
        if mean_t is not None and std_t is not None:
            batch = (batch - mean_t) / std_t
        batch = batch.to(device, non_blocking=True)
        logits = classifier(batch)
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1).detach().cpu().numpy()

        batch_labels = torch.from_numpy(labels[start : start + batch_size]).to(device)
        req_conf = probs.gather(1, batch_labels.view(-1, 1)).squeeze(1).detach().cpu().numpy()

        preds_list.append(preds)
        conf_list.append(req_conf)

    if was_training:
        classifier.train()

    y_pred = np.concatenate(preds_list, axis=0)
    req_confs = np.concatenate(conf_list, axis=0)
    matches = (y_pred == labels)

    per_class: Dict[int, float] = {}
    for cls_id in sorted(np.unique(labels).tolist()):
        mask = labels == cls_id
        per_class[int(cls_id)] = float(matches[mask].mean())

    agreement = float(matches.mean())
    return {
        "agreement": agreement,
        "agreement_pct": agreement * 100.0,
        "per_class_agreement": per_class,
        "mean_requested_confidence": float(req_confs.mean()),
        "num_samples": int(labels.shape[0]),
        "predicted_labels": y_pred,
    }


@torch.no_grad()
def copy_check(
    generated: ImageSource,
    train_images: ImageSource,
    *,
    query_chunk_size: int = 64,
    train_chunk_size: int = 2048,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Find the nearest TRAIN image (by L2 pixel distance in [0, 1]) for every generated image.
    Chunked computation keeps peak memory low even for 5,000 generated x 11,700 TRAIN images.
    """
    gen_t = _as_nchw_float01(generated, strict_range=True)
    trn_t = _as_nchw_float01(train_images, strict_range=True)

    if gen_t.shape[1:] != trn_t.shape[1:]:
        raise ValueError(
            f"Shape mismatch: generated {tuple(gen_t.shape[1:])} vs train {tuple(trn_t.shape[1:])}."
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_gen = gen_t.shape[0]
    n_trn = trn_t.shape[0]
    num_pixels = int(np.prod(gen_t.shape[1:]))
    sqrt_pixels = math.sqrt(num_pixels)

    gen_flat = gen_t.view(n_gen, num_pixels)
    trn_flat = trn_t.view(n_trn, num_pixels)

    nearest_indices = np.empty(n_gen, dtype=np.int64)
    nearest_dists = np.empty(n_gen, dtype=np.float32)

    for q_start in range(0, n_gen, query_chunk_size):
        q_end = min(q_start + query_chunk_size, n_gen)
        q = gen_flat[q_start:q_end].to(device, non_blocking=True)

        best_d = torch.full((q_end - q_start,), float("inf"), device=device, dtype=torch.float32)
        best_i = torch.zeros((q_end - q_start,), device=device, dtype=torch.long)

        for t_start in range(0, n_trn, train_chunk_size):
            t_end = min(t_start + train_chunk_size, n_trn)
            t = trn_flat[t_start:t_end].to(device, non_blocking=True)
            dists = torch.cdist(q, t, p=2.0)
            chunk_min_d, chunk_min_i = dists.min(dim=1)
            improved = chunk_min_d < best_d
            best_d[improved] = chunk_min_d[improved]
            best_i[improved] = chunk_min_i[improved] + t_start

        nearest_dists[q_start:q_end] = best_d.cpu().numpy()
        nearest_indices[q_start:q_end] = best_i.cpu().numpy()

    rmse = nearest_dists / sqrt_pixels
    return {
        "nearest_indices": nearest_indices,
        "distances": nearest_dists,
        "rmse_per_pixel": rmse,
        "min_distance": float(nearest_dists.min()),
        "mean_distance": float(nearest_dists.mean()),
        "median_distance": float(np.median(nearest_dists)),
        "min_rmse": float(rmse.min()),
        "mean_rmse": float(rmse.mean()),
        "median_rmse": float(np.median(rmse)),
    }


def plot_copy_check_grid(
    generated: ImageSource,
    train_images: ImageSource,
    copy_result: Dict[str, Any],
    save_path: str | Path,
    max_samples: int = 8,
) -> Path:
    """
    Save Figure 6 style side-by-side grid: generated image (top row) vs nearest TRAIN image (bottom row).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gen_t = _as_nchw_float01(generated, strict_range=True)
    trn_t = _as_nchw_float01(train_images, strict_range=True)

    k = min(max_samples, gen_t.shape[0])
    indices = copy_result["nearest_indices"][:k]
    rmse = copy_result["rmse_per_pixel"][:k]

    fig, axes = plt.subplots(2, k, figsize=(2.2 * k, 4.6))
    if k == 1:
        axes = np.array(axes).reshape(2, 1)

    for col in range(k):
        gen_img = gen_t[col].permute(1, 2, 0).numpy()
        nn_img = trn_t[int(indices[col])].permute(1, 2, 0).numpy()

        axes[0, col].imshow(gen_img)
        axes[0, col].set_title(f"Gen #{col}\nRMSE={rmse[col]:.3f}", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(nn_img)
        axes[1, col].set_title(f"TRAIN #{int(indices[col])}", fontsize=9)
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("Generated", fontsize=10)
    axes[1, 0].set_ylabel("Nearest TRAIN", fontsize=10)
    plt.tight_layout()

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_recon(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    if isinstance(output, dict):
        for key in ("recon", "x_hat", "reconstructed", "output"):
            if key in output:
                return output[key]
    raise TypeError(
        f"Could not extract reconstruction tensor from model output of type {type(output).__name__}."
    )


@torch.no_grad()
def recon_error_per_pixel(
    model: nn.Module,
    val_images: ImageSource,
    *,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Compute per-pixel reconstruction error (MSE, MAE, PSNR) on VAL images strictly in [0, 1].
    Supports models returning a Tensor, tuple/list (recon, ...), or dict with key 'recon'.
    """
    imgs = _as_nchw_float01(val_images, strict_range=True)
    if device is None:
        device = _infer_device(model)

    was_training = model.training
    model.eval()

    se_sum = 0.0
    ae_sum = 0.0
    total_elements = 0

    for start in range(0, imgs.shape[0], batch_size):
        x = imgs[start : start + batch_size].to(device, non_blocking=True)
        recon = _extract_recon(model(x)).float()
        if recon.shape != x.shape:
            raise ValueError(
                f"Reconstruction shape {tuple(recon.shape)} does not match input shape {tuple(x.shape)}."
            )
        diff = recon - x
        se_sum += float((diff * diff).sum().item())
        ae_sum += float(diff.abs().sum().item())
        total_elements += int(x.numel())

    if was_training:
        model.train()

    mse = se_sum / max(total_elements, 1)
    mae = ae_sum / max(total_elements, 1)
    psnr_db = float("inf") if mse <= 0.0 else float(10.0 * math.log10(1.0 / mse))

    return {
        "mse_per_pixel": float(mse),
        "mae_per_pixel": float(mae),
        "psnr_db": psnr_db,
        "num_samples": int(imgs.shape[0]),
    }
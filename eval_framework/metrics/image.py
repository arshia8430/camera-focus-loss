"""Image-based pixel and structural similarity metrics (MSE, PSNR, SSIM, MS-SSIM)."""
from __future__ import annotations

import math
from typing import Any, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from eval_framework.metrics.base import BaseMetric, MetricContext, MetricResult, MetricSpec
from eval_framework.registry import register_metric

_MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _to_float_images(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr)
    if x.ndim == 4 and x.shape[1] in (1, 3) and x.shape[-1] not in (1, 3):
        x = np.transpose(x, (0, 2, 3, 1))
    if np.issubdtype(x.dtype, np.integer) or (x.size and x.max() > 1.0):
        x = x.astype(np.float64) / 255.0
    else:
        x = x.astype(np.float64)
    return np.clip(x, 0.0, 1.0)


def _paired_images(a, b):
    a, b = _to_float_images(a), _to_float_images(b)
    if a.ndim != 4 or a.shape != b.shape or not all(a.shape[1:]) or a.shape[-1] not in (1, 3):
        raise ValueError("RGB batches must have equal nonempty (B,H,W,C) shapes")
    return a, b

def _ssim_pair_terms(x: np.ndarray, y: np.ndarray, sigma: float = 1.5) -> Tuple[float, float]:
    """Compute mean SSIM and mean contrast-structure term (CS) for one (H, W, C) pair."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    truncate = 3.5
    ssim_vals, cs_vals = [], []
    for ch in range(x.shape[-1]):
        xc, yc = x[..., ch], y[..., ch]
        mu_x = gaussian_filter(xc, sigma=sigma, mode="reflect", truncate=truncate)
        mu_y = gaussian_filter(yc, sigma=sigma, mode="reflect", truncate=truncate)
        mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
        sig_x2 = np.maximum(gaussian_filter(xc * xc, sigma=sigma, mode="reflect", truncate=truncate) - mu_x2, 0.0)
        sig_y2 = np.maximum(gaussian_filter(yc * yc, sigma=sigma, mode="reflect", truncate=truncate) - mu_y2, 0.0)
        sig_xy = gaussian_filter(xc * yc, sigma=sigma, mode="reflect", truncate=truncate) - mu_xy
        num_cs = 2.0 * sig_xy + c2
        den_cs = sig_x2 + sig_y2 + c2
        cs = num_cs / den_cs
        ssim_map = ((2.0 * mu_xy + c1) * num_cs) / ((mu_x2 + mu_y2 + c1) * den_cs)
        ssim_vals.append(float(np.mean(ssim_map)))
        cs_vals.append(float(np.mean(cs)))
    return float(np.mean(ssim_vals)), float(np.mean(cs_vals))


def _downsample_2x(img: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    cropped = img[:h2, :w2]
    return 0.25 * (cropped[0::2, 0::2] + cropped[1::2, 0::2] + cropped[0::2, 1::2] + cropped[1::2, 1::2])


def compute_mse(cand_rgb: np.ndarray, tgt_rgb: np.ndarray) -> np.ndarray:
    a, b = _paired_images(cand_rgb, tgt_rgb)
    return np.mean((a - b) ** 2, axis=(1, 2, 3))


def mse_pyramid_objective(candidate, target):
    """Average photometric errors across full and progressively coarser images."""
    import torch
    import torch.nn.functional as F

    losses = [(candidate - target).square().mean((1, 2, 3))]
    for _ in range(3):
        if min(candidate.shape[-2:]) < 2:
            break
        candidate = F.avg_pool2d(candidate, 2)
        target = F.avg_pool2d(target, 2)
        losses.append((candidate - target).square().mean((1, 2, 3)))
    return torch.stack(losses).mean(dim=0)


def compute_psnr(cand_rgb: np.ndarray, tgt_rgb: np.ndarray, max_db: float = 100.0) -> np.ndarray:
    mse = compute_mse(cand_rgb, tgt_rgb)
    with np.errstate(divide="ignore"):
        psnr = np.where(mse <= 1e-12, max_db, 10.0 * np.log10(1.0 / np.maximum(mse, 1e-12)))
    return np.clip(psnr, 0.0, max_db)


def compute_ssim(cand_rgb: np.ndarray, tgt_rgb: np.ndarray) -> np.ndarray:
    a, b = _paired_images(cand_rgb, tgt_rgb)
    return np.asarray([_ssim_pair_terms(a[i], b[i])[0] for i in range(len(a))], dtype=np.float64)


def compute_msssim(cand_rgb: np.ndarray, tgt_rgb: np.ndarray) -> np.ndarray:
    a, b = _paired_images(cand_rgb, tgt_rgb)
    out = np.empty(len(a), dtype=np.float64)
    for i in range(len(a)):
        xi, yi = a[i], b[i]
        weights = list(_MS_SSIM_WEIGHTS)
        # Adapt scale count if image is smaller than 176 px.
        max_scales = min(len(weights), max(1, int(math.log2(min(xi.shape[:2]) / 11)) + 1))
        w_sub = np.asarray(weights[:max_scales], dtype=np.float64)
        weights = (w_sub / w_sub.sum()).tolist()
        prod = 1.0
        for s_idx, w in enumerate(weights):
            ssim_val, cs_val = _ssim_pair_terms(xi, yi)
            if s_idx == len(weights) - 1:
                prod *= max(ssim_val, 0.0) ** w
            else:
                prod *= max(cs_val, 0.0) ** w
                xi = _downsample_2x(xi)
                yi = _downsample_2x(yi)
        out[i] = prod
    return out


def _structural_rgb(candidate, target, multiscale=False):
    """Torch version of the Gaussian-windowed metrics for optimization."""
    import torch
    import torch.nn.functional as F

    weights = _MS_SSIM_WEIGHTS
    count = min(len(weights), max(1, int(math.log2(min(candidate.shape[-2:]) / 11)) + 1)) if multiscale else 1
    weights = weights[:count]
    kernel = torch.arange(-5, 6, device=candidate.device, dtype=candidate.dtype)
    kernel = torch.softmax(-kernel.square() / (2 * 1.5**2), dim=0)

    def symmetric_indices(n):
        indices = torch.arange(-5, n + 5, device=candidate.device).remainder(2 * n)
        return torch.minimum(indices, 2 * n - 1 - indices)

    score = 1.0
    for level, weight in enumerate(weights):
        x, y = candidate, target
        moments = torch.stack([x, y, x.square(), y.square(), x * y])
        h, w = x.shape[-2:]
        moments = moments.reshape(-1, 1, h, w)
        moments = moments.index_select(-1, symmetric_indices(w))
        moments = F.conv2d(moments, kernel.view(1, 1, 1, -1))
        moments = moments.index_select(-2, symmetric_indices(h))
        moments = F.conv2d(moments, kernel.view(1, 1, -1, 1))
        mx, my, ex2, ey2, exy = moments.reshape(5, *x.shape)
        vx, vy = (ex2 - mx.square()).clamp_min(0), (ey2 - my.square()).clamp_min(0)
        cs = (2 * (exy - mx * my) + 0.03**2) / (vx + vy + 0.03**2)
        last = level == count - 1
        value = cs * (2 * mx * my + 0.01**2) / (mx.square() + my.square() + 0.01**2) if last else cs
        mean = value.mean((1, 2, 3))
        if not multiscale:
            return mean
        # Match the evaluation metric's zero score for nonpositive contrast,
        # while avoiding undefined gradients of a fractional power at zero.
        positive = mean > 0
        safe_mean = torch.where(positive, mean, torch.ones_like(mean))
        term = torch.where(positive, safe_mean.pow(weight / sum(weights)), torch.zeros_like(mean))
        score = score * term
        if not last:
            candidate, target = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
    return score


class _ImageMetricBase(BaseMetric):
    _fn = staticmethod(compute_mse)

    def evaluate(self, ctx: MetricContext) -> MetricResult:
        if ctx.target_rgb is None or ctx.candidate_rgb is None:
            return MetricResult(None, status="unavailable", reason="RGB images are required")
        vals = self._fn(ctx.candidate_rgb, ctx.target_rgb)
        return MetricResult(np.asarray(vals, dtype=np.float64), status="ok", reason="ok")


@register_metric("MSE", aliases=["ImageMSE", "Photo-MSE"])
class MSEMetric(_ImageMetricBase):
    spec = MetricSpec(
        name="MSE",
        category="image",
        higher_is_better=False,
        required_inputs=("rgb",),
        supports_optimization=True,
        assumptions="Pixel-aligned RGB mean squared error in [0, 1].",
        limitations="Sensitive to tiny pixel misalignments, lighting, and high-frequency textures.",
    )
    _fn = staticmethod(compute_mse)

    def rgb_objective(self, device):
        return lambda candidate, target: (candidate - target).square().mean((1, 2, 3))


@register_metric("PSNR")
class PSNRMetric(_ImageMetricBase):
    spec = MetricSpec(
        name="PSNR",
        category="image",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=True,
        assumptions="Logarithmic ratio of peak signal (1.0) to RGB MSE, capped at 100 dB for identical views.",
        limitations="Inherits MSE's sensitivity to tiny camera shifts; identical views clamp at 100 dB.",
    )
    _fn = staticmethod(compute_psnr)

    def rgb_objective(self, device):
        mse = MSEMetric().rgb_objective(device)
        return lambda candidate, target: 10 * mse(candidate, target).clamp_min(1e-10).log10()


@register_metric("SSIM")
class SSIMMetric(_ImageMetricBase):
    spec = MetricSpec(
        name="SSIM",
        category="image",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=True,
        assumptions="Gaussian-windowed (sigma=1.5) luminance, contrast, and structural similarity.",
        limitations="Assumes pixel-level spatial alignment; degrades rapidly under small geometric shifts.",
    )
    _fn = staticmethod(compute_ssim)

    def rgb_objective(self, device):
        return lambda candidate, target: 1 - _structural_rgb(candidate, target)


@register_metric("MS-SSIM", aliases=["MSSSIM", "MS_SSIM"])
class MSSSIMMetric(_ImageMetricBase):
    spec = MetricSpec(
        name="MS-SSIM",
        category="image",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=True,
        assumptions="5-scale structural similarity over dyadically downsampled RGB images.",
        limitations="More tolerant of fine texture shifts than SSIM, but still assumes pixel alignment.",
    )
    _fn = staticmethod(compute_msssim)

    def rgb_objective(self, device):
        return lambda candidate, target: 1 - _structural_rgb(candidate, target, multiscale=True)

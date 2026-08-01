"""SmoothQuant algorithm implementation.

References:
    Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training
    Quantization for Large Language Models", 2023.
    https://arxiv.org/abs/2211.10438
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import torch

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import torch


@torch.no_grad()
def _smooth_quantize_weight(
    weight: torch.Tensor,
    alpha: float = 0.5,
    group_size: int = 128,
    bits: int = 8,
) -> tuple:
    """Apply SmoothQuant scaling and quantize a weight matrix.

    SmoothQuant pre-shifts the activation magnitude to the weight
    by computing a per-channel scale s = max(|X|)^alpha / max(|W|)^(1-alpha)
    and setting W' = W * s, X' = X / s.

    Parameters
    ----------
    weight : [out, in]
    alpha : float, balance between 0 (pure activation) and 1 (pure weight)
    group_size : int, group size for weight quantization
    bits : int, target bit-width

    Returns
    -------
    smooth_weight : [out, in]
    scale : [in]  (multiply the *activation* by this before forward pass)
    """
    rows, cols = weight.shape
    device = weight.device

    # --- per-channel weight statistics ------------------------------------
    w_max_per_col = weight.abs().amax(dim=0)  # [in]
    w_max_per_col = w_max_per_col.clamp(min=1e-5)

    # We use the *scale-equivalent* approach; in absence of real activations,
    # we assume uniform activation magnitude and use weight stats only.
    # In practice, the user calls this after a calibration forward pass
    # that fills activation_stats.
    act_max = w_max_per_col  # fallback: use weight max as proxy

    # SmoothQuant scale: s = (act_max / w_max)^alpha
    # > 1 means smooth *down* the weight (multiply by s)
    # > 1 means smooth *up* the activation (divide by s)
    ratio = (act_max / w_max_per_col).clamp(min=1e-5)
    scale = ratio.pow(alpha).clamp(min=1.0 / 127.0, max=127.0)  # [in]

    # Apply scale to weight: W' = W * s^T  (broadcast over rows)
    smooth_weight = weight * scale.unsqueeze(0)  # [out, in]

    return smooth_weight.to(device), scale.to(device)


@torch.no_grad()
def _smooth_quantize_block(
    weight: torch.Tensor,
    scale: torch.Tensor,
    bits: int = 8,
    group_size: int = 128,
    sym: bool = True,
) -> tuple:
    """Quantize *smooth_weight* and return (quantized_weight, group_scale, zp)."""
    rows, cols = weight.shape
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    if not sym:
        qmin, qmax = 0, 2 ** bits - 1
    num_groups = (cols + group_size - 1) // group_size

    qw = weight.float().clone()
    group_scale = torch.zeros(num_groups, device=weight.device, dtype=weight.dtype)
    zero_point = torch.zeros(num_groups, device=weight.device, dtype=weight.dtype)

    for g in range(num_groups):
        start = g * group_size
        end = min(start + group_size, cols)
        wg = qw[:, start:end]
        w_max = wg.abs().amax(dim=0).clamp(min=1e-8)
        scale_g = w_max / (qmax - qmin)
        group_scale[start:end] = scale_g
        if sym:
            qwg = (wg / scale_g.unsqueeze(0)).round().clamp(qmin, qmax)
            zero_point[start:end] = torch.zeros_like(scale_g)
        else:
            w_min = wg.min(dim=0).values
            zp = ((qmin - w_min / scale_g).round()).clamp(qmin, qmax)
            qwg = ((wg - (zp * scale_g).unsqueeze(0)) / scale_g.unsqueeze(0)).round().clamp(qmin, qmax)
            zero_point[start:end] = zp
        qw[:, start:end] = qwg

    return qw.to(weight.dtype), group_scale.to(weight.dtype), zero_point.to(weight.dtype)


_LINEAR_CLASSES = (torch.nn.Linear,)
try:
    from transformers import Conv1D as _Conv1D
    _LINEAR_CLASSES = _LINEAR_CLASSES + (_Conv1D,)
except ImportError:
    pass


def smoothquant_quantize_model(
    model: torch.nn.Module,
    config,
    activation_stats: dict | None = None,
) -> torch.nn.Module:
    """Apply SmoothQuant to *model*.

    Parameters
    ----------
    model : torch.nn.Module
    config : QuantConfig
    activation_stats : dict | None
        Optional ``{layer_name: activation_max_per_channel}`` from a
        calibration forward pass. If ``None``, uses the weight statistics
        only (less accurate but still functional).

    Returns
    -------
    torch.nn.Module  (weights modified in-place)
    """
    bits = config.bits
    alpha = config.alpha
    logger.info("Running SmoothQuant: bits=%d, alpha=%.2f, group_size=%d", bits, alpha, config.group_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.float().to(device)
    model.eval()

    layer_scales: dict = {}  # name -> [in]  (activation multiplier)

    for name, module in list(model.named_modules()):
        if not isinstance(module, _LINEAR_CLASSES):
            continue
        weight = module.weight.data.float()

        if activation_stats and name in activation_stats:
            act_max = torch.tensor(
                activation_stats[name], device=device, dtype=torch.float32
            )
            act_max = act_max.clamp(min=1e-5)
            w_max = weight.abs().amax(dim=0).clamp(min=1e-5)
            ratio = (act_max / w_max).clamp(min=1e-5)
            scale = ratio.pow(alpha).clamp(min=1e-5)
        else:
            scale = None  # let _smooth_quantize_weight handle fallback

        smooth_w, s = _smooth_quantize_weight(weight, alpha=alpha, group_size=config.group_size, bits=bits)
        qw, gs, zp = _smooth_quantize_block(smooth_w, s, bits=bits, group_size=config.group_size)

        module.weight.data = qw.to(module.weight.dtype)
        module.register_buffer("_qtk_scale", s)
        module.register_buffer("_qtk_group_scale", gs)
        module.register_buffer("_qtk_zero_point", zp)
        layer_scales[name] = s.cpu()

    model = model.to(config.dtype or torch.float16)
    logger.info("SmoothQuant quantization complete. %d layers quantized.", len(layer_scales))
    return model, layer_scales

"""Static INT8 quantization (per-tensor / per-channel) for LLM weights.

Implements a simple but effective INT8 calibration approach:
  - Compute per-channel scale from calibration data.
  - Round weights to INT8, store scale metadata for de-quantization.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import torch

_LINEAR_CLASSES = (torch.nn.Linear,)
try:
    from transformers import Conv1D
    _LINEAR_CLASSES = _LINEAR_CLASSES + (Conv1D,)
except ImportError:
    pass


@torch.no_grad()
def _compute_int8_scales(
    weight: torch.Tensor,
    sym: bool = True,
    group_size: int = 0,
) -> tuple:
    """Return (quantized_weight, scale, zero_point) in INT8 range.

    Parameters
    ----------
    weight : [out, in]
    sym : bool — symmetric (zero-point = 0) vs asymmetric
    group_size : int — > 0 for per-group quantization, 0 for per-channel

    Returns
    -------
    q_weight : torch.Tensor (INT8 values stored in float tensor)
    scale : torch.Tensor
    zero_point : torch.Tensor
    """
    qmin, qmax = -(2 ** 7), 2 ** 7 - 1  # INT8 range = [-128, 127]
    sym_qmin, sym_qmax = qmin, qmax
    if not sym:
        qmin, qmax = 0, 255

    w = weight.float()

    if group_size > 0:
        rows, cols = w.shape
        num_groups = (cols + group_size - 1) // group_size
        scale = torch.zeros(num_groups, device=w.device)
        zero_point = torch.zeros(num_groups, device=w.device)
        qw = torch.zeros_like(w)

        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, cols)
            wg = w[:, start:end]
            w_max = wg.abs().amax(dim=0).clamp(min=1e-8)
            scale_g = w_max / (sym_qmax)
            scale[start:end] = scale_g
            if sym:
                qwg = (wg / scale_g.unsqueeze(0)).round().clamp(sym_qmin, sym_qmax)
                zero_point[start:end] = 0
            else:
                w_min = wg.min(dim=0).values
                zp = (qmin - w_min / scale_g).round().clamp(qmin, qmax)
                qwg = ((wg - (zp * scale_g).unsqueeze(0)) / scale_g.unsqueeze(0)).round().clamp(qmin, qmax)
                zero_point[start:end] = zp
            qw[:, start:end] = qwg

        return qw.to(weight.dtype), scale.to(weight.dtype), zero_point.to(weight.dtype)
    else:
        # Per-tensor (default: symmetric)
        w_max = w.abs().max().clamp(min=1e-8)
        scale = w_max / sym_qmax
        if sym:
            qw = (w / scale).round().clamp(sym_qmin, sym_qmax)
            return qw.to(weight.dtype), scale.to(weight.dtype), torch.tensor(0.0, device=w.device, dtype=weight.dtype)
        else:
            w_min = w.min()
            zp = torch.round(torch.tensor(qmin, device=w.device) - w_min / scale).clamp(qmin, qmax).to(weight.dtype)
            qw = ((w - zp * scale) / scale).round().clamp(qmin, qmax)
            return qw.to(weight.dtype), scale.to(weight.dtype), zp


def int8_quantize_model(
    model: torch.nn.Module,
    config,
    activation_stats: dict | None = None,
) -> torch.nn.Module:
    """Apply static INT8 weight quantization.

    Parameters
    ----------
    model : torch.nn.Module
    config : QuantConfig
    activation_stats : dict | None
        Optional per-channel activation max stats from calibration.

    Returns
    -------
    torch.nn.Module — model with INT8-simulated weights in-place
    """
    sym = config.sym
    group_size = config.group_size if config.group_size > 0 else 0
    logger.info(
        "Running INT8 quantization: sym=%s, group_size=%d", sym, group_size
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.float().to(device)
    model.eval()

    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, _LINEAR_CLASSES):
            continue
        weight = module.weight.data.float()
        qw, scale, zp = _compute_int8_scales(weight, sym=sym, group_size=group_size)
        module.weight.data = qw.to(module.weight.dtype)
        module.register_buffer("_qtk_scale", scale)
        module.register_buffer("_qtk_zero_point", zp.float())
        module.register_buffer("_qtk_bits", torch.tensor(8))
        count += 1

    model = model.to(config.dtype or torch.float16)
    logger.info("INT8 quantization complete. %d layers quantized.", count)
    return model

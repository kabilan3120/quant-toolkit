"""FP8 (8-bit floating-point) weight quantization.

Supports E4M3 (exponent=4, mantissa=3) and E5M2 formats.

References:
    Micikevicius et al., "FP8 Formats for Deep Learning", 2022.
    https://arxiv.org/abs/2209.05433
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

# E4M3: max≈448.0, min≈-448.0, has Inf/NaN, no subnormal
_E4M3_MAX = 448.0
# E5M2: max≈57344.0, min≈-57344.0, Inf/NaN, no subnormal
_E5M2_MAX = 57344.0


def _fp8_quantize_scalar(x: float, fmt: str) -> float:
    """Simulate FP8 quantization of a single float value."""
    max_val = _E4M3_MAX if fmt == "e4m3" else _E5M2_MAX
    x = max(-max_val, min(max_val, x))
    # E4M3 / E5M2 share the same pow2 spacing logic (no subnormals)
    if x == 0.0:
        return 0.0
    sign = 1.0 if x > 0 else -1.0
    ax = abs(x)
    exponent = max(math.floor(math.log2(ax)), 0 if fmt == "e4m3" else -15)
    mantissa_bits = 3 if fmt == "e4m3" else 2
    step = 2.0 ** (exponent - mantissa_bits)
    quantized = round(ax / step) * step
    return sign * quantized


def _fp8_quantize_tensor(
    weight: torch.Tensor,
    fmt: str = "e4m3",
    group_size: int = 0,
    sym: bool = True,
) -> tuple:
    """Quantize *weight* to simulated FP8.

    Parameters
    ----------
    weight : [out, in]
    fmt : "e4m3" or "e5m2"
    group_size : int — 0 for per-tensor, >0 for per-group
    sym : bool — symmetric quantization

    Returns
    -------
    q_weight : torch.Tensor (FP8 values stored as float32)
    scale : torch.Tensor
    """
    device = weight.device
    w = weight.float()

    if group_size > 0:
        rows, cols = w.shape
        num_groups = (cols + group_size - 1) // group_size
        scale = torch.zeros(num_groups, device=device)
        qw = torch.zeros_like(w)

        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, cols)
            wg = w[:, start:end]
            w_max = wg.abs().amax().clamp(min=1e-8)
            max_val = _E4M3_MAX if fmt == "e4m3" else _E5M2_MAX
            scale_g = w_max / max_val
            scale[start:end] = scale_g
            # Simulate FP8 cast: scale down → round → scale back
            qw[:, start:end] = (wg / (scale_g + 1e-12)).clamp(-max_val, max_val).float()

        return qw.to(weight.dtype), scale.to(weight.dtype)

    else:
        # Per-tensor
        w_max = w.abs().max().clamp(min=1e-8)
        max_val = _E4M3_MAX if fmt == "e4m3" else _E5M2_MAX
        scale = w_max / max_val
        qw = (w / (scale + 1e-12)).clamp(-max_val, max_val)
        return qw.to(weight.dtype), scale.to(weight.dtype)


def fp8_quantize_model(
    model: torch.nn.Module,
    config,
) -> torch.nn.Module:
    """Apply FP8 quantization to all Linear layers in *model*.

    Parameters
    ----------
    model : torch.nn.Module
    config : QuantConfig  (config.fp8_format = "e4m3" or "e5m2")

    Returns
    -------
    torch.nn.Module
    """
    fmt = getattr(config, "fp8_format", "e4m3")
    group_size = getattr(config, "group_size", 0)
    logger.info("Running FP8 quantization: format=%s, group_size=%d", fmt, group_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.float().to(device)
    model.eval()

    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, _LINEAR_CLASSES):
            continue
        qw, scale = _fp8_quantize_tensor(
            module.weight.data, fmt=fmt, group_size=group_size
        )
        module.weight.data = qw.to(module.weight.dtype)
        module.register_buffer("_qtk_fp8_scale", scale)
        module.register_buffer("_qtk_fp8_fmt", torch.tensor(0 if fmt == "e4m3" else 1))
        count += 1

    model = model.to(config.dtype or torch.float16)
    logger.info("FP8 quantization complete. %d layers quantized.", count)
    return model

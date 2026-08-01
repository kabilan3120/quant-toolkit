"""RTN (Round-to-Nearest) — zero-calibration weight quantization.

The simplest quantization method: just round each weight to the nearest
quantization grid point.  No training data or calibration needed.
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
def _rtn_quantize_weight(
    weight: torch.Tensor,
    bits: int,
    group_size: int,
    sym: bool,
) -> tuple:
    """Round-to-nearest quantization of a weight matrix.

    Parameters
    ----------
    weight : [out, in]
    bits : target bit-width
    group_size : >0 for per-group, 0 for per-channel/per-tensor
    sym : symmetric quantization

    Returns
    -------
    q_weight, scale, zero_point
    """
    rows, cols = weight.shape
    w = weight.float()
    qmin = 0 if not sym else -(2 ** (bits - 1))
    qmax = (2 ** bits - 1) if not sym else (2 ** (bits - 1) - 1)

    if group_size > 0:
        num_groups = (cols + group_size - 1) // group_size
        scale = torch.zeros(num_groups, device=w.device)
        zero_point = torch.zeros(num_groups, device=w.device)
        qw = torch.zeros_like(w)

        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, cols)
            wg = w[:, start:end]
            w_max = wg.abs().amax(dim=0).clamp(min=1e-8)
            scale_g = w_max / ((qmax - qmin) / 2 if sym else qmax)
            scale[start:end] = scale_g
            if sym:
                qwg = (wg / (scale_g.unsqueeze(0))).round().clamp(qmin, qmax)
            else:
                w_min = wg.min(dim=0).values
                zp = (qmin - w_min / scale_g).round().clamp(qmin, qmax)
                qwg = ((wg - (zp * scale_g).unsqueeze(0)) / scale_g.unsqueeze(0)).round().clamp(qmin, qmax)
                zero_point[start:end] = zp
            qw[:, start:end] = qwg

        return qw.to(weight.dtype), scale.to(weight.dtype), zero_point.to(weight.dtype)

    else:
        # Per-tensor
        w_max = w.abs().max().clamp(min=1e-8)
        scale = w_max / (float(qmax) if not sym else float(qmax))
        if sym:
            qw = (w / scale).round().clamp(qmin, qmax)
            return qw.to(weight.dtype), scale.to(weight.dtype), torch.tensor(0.0, device=w.device)
        else:
            w_min = w.min()
            zp = (qmin - w_min / scale).round().clamp(qmin, qmax)
            qw = ((w - zp * scale) / scale).round().clamp(qmin, qmax)
            return qw.to(weight.dtype), scale.to(weight.dtype), zp


def rtn_quantize_model(
    model: torch.nn.Module,
    config,
) -> torch.nn.Module:
    """Apply Round-to-Nearest quantization to *model*.

    Parameters
    ----------
    model : torch.nn.Module
    config : QuantConfig

    Returns
    -------
    torch.nn.Module
    """
    bits = config.bits
    logger.info("Running RTN quantize: bits=%d, group_size=%d, sym=%s", bits, config.group_size, config.sym)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.float().to(device)
    model.eval()

    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, _LINEAR_CLASSES):
            continue
        qw, scale, zp = _rtn_quantize_weight(
            module.weight.data, bits=bits,
            group_size=config.group_size, sym=config.sym,
        )
        module.weight.data = qw.to(module.weight.dtype)
        module.register_buffer("_qtk_scale", scale)
        module.register_buffer("_qtk_zero_point", zp.float())
        module.register_buffer("_qtk_bits", torch.tensor(bits))
        count += 1

    model = model.to(config.dtype or torch.float16)
    logger.info("RTN quantization complete. %d layers quantized.", count)
    return model

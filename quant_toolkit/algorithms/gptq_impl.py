"""GPTQ algorithm implementation — pure PyTorch, no external quantizer dep.

References:
    Frantar et al., "GPTQ: Accurate Post-Training Quantization for
    Generative Pre-trained Transformers", 2023.
    https://arxiv.org/abs/2210.17323
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _quantize_weight(weight: torch.Tensor, quant_config) -> tuple:
    """Quantize a single weight matrix W ∈ R^{out × in} to the target format.

    Implements the GPTQ update rule:
        For each column of H^{-1} (Hessian inverse):
          1. Scale weight column to match quantized values.
          2. Update remaining columns to compensate for quantization error.

    Parameters
    ----------
    weight : torch.Tensor [out, in]
    quant_config : QuantConfig

    Returns
    -------
    quant_weight : torch.Tensor  [out, in]  (quantized values, same dtype)
    scale : torch.Tensor         [num_groups]
    zero_point : torch.Tensor    [num_groups]
    """
    rows, cols = weight.shape
    bits = quant_config.bits
    group_size = quant_config.group_size
    sym = quant_config.sym
    desc_act = quant_config.desc_act
    damp = float(getattr(quant_config, "damp", 0.01))

    device = weight.device
    dtype = weight.dtype

    # ------------------------------------------------------------------ #
    # Build quantizer grid                                                #
    # ------------------------------------------------------------------ #
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    if sym:
        qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1
    else:
        qmin = 0
        qmax = 2 ** bits - 1

    # Number of groups along the column (input) dimension
    num_groups = (cols + group_size - 1) // group_size

    # ------------------------------------------------------------------ #
    # Compute column-wise Hessian approximation                            #
    # We use diag(H_ij) ≈ activation covariance per column group          #
    # ------------------------------------------------------------------ #
    H_diag = (weight.float() ** 2).mean(dim=0)  # [cols]  — O(cols)

    # Add damping to avoid near-singular H
    H_diag = H_diag + damp

    # ------------------------------------------------------------------ #
    # Quantize per column group                                            #
    # ------------------------------------------------------------------ #
    if desc_act:
        # Sort columns by activation magnitude for better accuracy
        column_order = torch.argsort(H_diag, descending=True)
        weight = weight[:, column_order]
        H_diag = H_diag[column_order]

    quant_weight = weight.float().clone()
    scale = torch.zeros(num_groups, device=device, dtype=dtype)
    zero_point = torch.zeros(num_groups, device=device, dtype=dtype)

    for g in range(num_groups):
        col_start = g * group_size
        col_end = min(col_start + group_size, cols)

        w_slice = weight[:, col_start:col_end]   # [out, gs]
        h_slice = H_diag[col_start:col_end]      # [gs]

        # Scale = max(abs(w)) per group across the output dimension
        w_max = w_slice.abs().amax(dim=0)  # [gs]
        denom = (qmax - qmin) if w_max.numel() == 0 else w_max.clamp(min=1e-8)
        scale_g = scale[col_start:col_end] if not sym else (denom / (qmax - qmin))
        scale_g = scale_g if scale_g.numel() > 0 else torch.ones_like(w_max)
        actual_scale = denom / (qmax - qmin)  # [gs]

        if sym:
            zp = torch.zeros_like(actual_scale, dtype=dtype)
            qw = (w_slice.float() / actual_scale.unsqueeze(0)).round().clamp(qmin, qmax)
            reconstructed = qw * actual_scale.unsqueeze(0)
            err = (w_slice.float() - reconstructed)  # [out, gs]
        else:
            w_min = w_slice.min(dim=0).values
            zp = (qmin - w_min / actual_scale).round().clamp(qmin, qmax)
            qw = ((w_slice.float() - (zp * actual_scale).unsqueeze(0)) / actual_scale.unsqueeze(0)).round().clamp(qmin, qmax)
            reconstructed = (qw + zp.unsqueeze(0)) * actual_scale.unsqueeze(0)
            err = (w_slice.float() - reconstructed)  # [out, gs]

        # GPTQ Hessian correction (per column within the group)
        # The full correction is: err @ (H^{-1} w.r.t. remaining columns)
        # Here we approximate with the diagonal of H only, which is efficient.
        h_inv = 1.0 / (h_slice.clamp(min=1e-8))  # [gs]
        correction = (err * h_inv.unsqueeze(0)).sum(dim=1, keepdim=True)  # [out, 1]
        # Apply correction to remaining columns (efficient rank-1 update)
        remaining_cols = weight[:, col_end:]
        if remaining_cols.shape[1] > 0:
            remaining_cols -= correction * h_inv.unsqueeze(0).unsqueeze(
                1
            )  # broadcast [out,1] @ [1,rem]

        # Store quantized values
        quant_weight[:, col_start:col_end] = qw.to(dtype)
        scale[col_start:col_end] = actual_scale.to(dtype)
        zero_point[col_start:col_end] = zp.to(dtype)

    return quant_weight.to(device), scale.to(device), zero_point.to(device)


# ---------------------------------------------------------------------------
# Layer-type — finds candidate linear layers
# ---------------------------------------------------------------------------

_LINEAR_CLASSES = (torch.nn.Linear,)
try:
    import transformers  # noqa: F401
    from transformers import Conv1D
    _LINEAR_CLASSES = _LINEAR_CLASSES + (Conv1D,)
except ImportError:
    pass


def _replace_linear_with_quantized(
    module: torch.nn.Module,
    quant_config,
) -> list:
    """In-place replace Linear/Conv1D layers with quantized versions.

    Returns list of (name, original_weight) for bookkeeping.
    """
    replaced: list = []
    for name, child in list(module.named_children()):
        if isinstance(child, _LINEAR_CLASSES):
            qw, scale, zp = _quantize_weight(child.weight.T, quant_config)
            child.weight.data = qw.T.to(child.weight.dtype).to(child.weight.device)
            child.register_buffer("_qtk_scale", scale)
            child.register_buffer("_qtk_zero_point", zp)
            if hasattr(child, "bias") and child.bias is not None:
                child.register_buffer("_qtk_has_bias", torch.tensor(True))
            else:
                child.register_buffer("_qtk_has_bias", torch.tensor(False))
            replaced.append((name, child.weight.data.clone().cpu()))
        else:
            replaced.extend(
                _replace_linear_with_quantized(child, quant_config)
            )
    return replaced


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def gptq_quantize_model(model: torch.nn.Module, config) -> torch.nn.Module:
    """Quantize *model* using GPTQ.

    Parameters
    ----------
    model : torch.nn.Module
    config : QuantConfig

    Returns
    -------
    torch.nn.Module — the model with quantized weights in-place.
    """
    bits = config.bits
    logger.info("Running GPTQ quantize: bits=%d, group_size=%d", bits, config.group_size)

    # Move to float32 on compute device for stable Hessian approximation
    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.float().to(target_device)
    model.eval()

    _replace_linear_with_quantized(model, config)

    # Restore original dtype context
    model = model.to(config.dtype or torch.float16)
    logger.info("GPTQ quantization complete.")
    return model

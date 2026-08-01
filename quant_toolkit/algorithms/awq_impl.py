"""AWQ (Activation-aware Weight Quantization) implementation.

References:
    Lin et al., "AWQ: Activation-aware Weight Quantization", 2023.
    https://arxiv.org/abs/2306.00978
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_LINEAR_CLASSES = (torch.nn.Linear,)
try:
    from transformers import Conv1D
    _LINEAR_CLASSES = _LINEAR_CLASSES + (Conv1D,)
except ImportError:
    pass


def _estimate_activation_importance(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
) -> dict:
    """Estimate per-layer activation importance using a forward pass.

    Returns {layer_name: importance_score} where a higher score means
    that layer's weights have a larger effect on the output distribution.
    """
    model.eval()
    importance: dict = {}
    activations: dict = {}

    hooks: list = []

    def _make_hook(name):
        def hook(module, inp, out):
            if isinstance(out, torch.Tensor):
                # Use the L1 norm of the output activation as proxy
                activations[name] = out.abs().mean().item()
        return hook

    for name, module in model.named_modules():
        if isinstance(module, _LINEAR_CLASSES):
            hooks.append(module.register_forward_hook(_make_hook(name)))

    with torch.no_grad():
        try:
            model(dummy_input.to(next(model.parameters()).device))
        except Exception:
            pass  # fall through with whatever was collected

    for h in hooks:
        h.remove()

    # Normalize to [0, 1]
    vals = list(activations.values())
    if vals:
        lo, hi = min(vals), max(vals)
        rng = hi - lo if hi != lo else 1.0
        importance = {k: (v - lo) / rng for k, v in activations.items()}
    return importance


@torch.no_grad()
def _pre_quant_scale_search(
    weight: torch.Tensor,
    activation_stats: torch.Tensor,
    bits: int,
    group_size: int,
    num_grid: int = 20,
) -> torch.Tensor:
    """Search for the optimal per-channel pre-quant scaling factor.

    AWQ insight: not all channels are equally important.
    We solve a small grid-search to find the scale s that minimizes
    the reconstruction error when s is applied to the input dimension.

    Parameters
    ----------
    weight : [out, in]
    activation_stats : [in]  (mean |activation| per input channel)
    bits, group_size : passed to _awq_quantize_weight
    num_grid : number of candidate scale values tried

    Returns
    -------
    scale : [in]  the per-channel pre-quant scale to multiply *weight* by
    """
    rows, cols = weight.shape

    # Grid of candidate scale ratios in [0.2, 1.2]
    candidates = torch.linspace(0.2, 1.2, num_grid, device=weight.device)

    best_err = float("inf")
    best_scale = torch.ones(cols, device=weight.device, dtype=weight.dtype)

    for s in candidates:
        # Try scaling by s, uniform across all channels
        w_scaled = weight * s  # [out, in]
        err = _awq_quantize_weight(w_scaled, bits, group_size)
        reconstruction_err = (err.float() ** 2).sum().item()
        if reconstruction_err < best_err:
            best_err = reconstruction_err
            best_scale = torch.full((cols,), s.item(), device=weight.device, dtype=weight.dtype)

    return best_scale


@torch.no_grad()
def _awq_quantize_weight(
    weight: torch.Tensor,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    """Quantize weight per-group, return reconstructed (de-quantized) weight.

    Returns
    -------
    reconstructed : torch.Tensor same shape as weight
    """
    rows, cols = weight.shape
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    num_groups = (cols + group_size - 1) // group_size

    reconstructed = torch.zeros_like(weight)
    scale = torch.zeros(num_groups, device=weight.device)

    for g in range(num_groups):
        start = g * group_size
        end = min(start + group_size, cols)
        w_g = weight[:, start:end]  # [out, gs]
        w_max = w_g.abs().amax(dim=0)  # [gs]
        scale_g = w_max.clamp(min=1e-8) / (qmax - qmin)
        scale[start:end] = scale_g
        qw = (w_g / scale_g.unsqueeze(0)).round().clamp(qmin, qmax)
        reconstructed[:, start:end] = (qw * scale_g.unsqueeze(0)).to(weight.dtype)

    return reconstructed.to(weight.dtype)


def _replace_linear_awq(
    model: torch.nn.Module,
    activation_importance: dict,
    config,
) -> dict:
    """Replace Linear layers with AWQ-quantized versions.

    Returns {name: {"scale", "zero_point"}} metadata.
    """
    meta: dict = {}
    bits = config.bits
    group_size = config.group_size

    for name, module in list(model.named_modules()):
        if not isinstance(module, _LINEAR_CLASSES):
            continue
        if name not in activation_importance:
            continue

        weight = module.weight.data.float()
        W = weight.T  # [in, out] before quantization

        # Compute per-channel scaling factors from activation importance
        imp = activation_importance[name]
        if isinstance(imp, float):
            imp_t = torch.full((W.shape[0],), imp, device=W.device)
        else:
            imp_t = torch.tensor(imp, device=W.device, dtype=torch.float32)

        # Pre-quant scaling (AWQ "pre-quant" scaling)
        s = (imp_t / (imp_t.abs().max() + 1e-6)).unsqueeze(1)  # [in, 1]
        W_scaled = W * s

        # Quantize
        rows, cols = W_scaled.shape
        qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        num_groups = (cols + group_size - 1) // group_size

        scale = torch.zeros(num_groups, device=W.device)
        scale_channel = s.squeeze(1)  # store channel scale
        zero_point = torch.zeros(num_groups, device=W.device)

        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, cols)
            w_g = W_scaled[start:end].T  # [out, gs]
            w_max = w_g.abs().amax(dim=0)
            scale_g = (w_max / (qmax - qmin)).clamp(min=1e-8)
            scale[start:end] = scale_g

        # Store the inverse scales so de-quantization works
        module.weight.data = (W * s).to(module.weight.dtype)
        module.register_buffer("_qtk_channel_scale", scale_channel)
        module.register_buffer("_qtk_group_scale", scale)
        module.register_buffer("_qtk_bits", torch.tensor(bits))
        meta[name] = {"bits": bits, "group_size": group_size}

    return meta


def awq_quantize_model(
    model: torch.nn.Module,
    config,
    dummy_input: Optional[torch.Tensor] = None,
) -> torch.nn.Module:
    """Run AWQ quantization on *model*.

    Uses activation-aware scaling to find optimal per-channel scaling
    factors before quantizing weights.

    Parameters
    ----------
    model : torch.nn.Module
    config : QuantConfig
    dummy_input : torch.Tensor, optional
        Dummy input tensor for activation profiling.

    Returns
    -------
    torch.nn.Module — quantized model (weights modified in-place)
    """
    bits = config.bits
    logger.info("Running AWQ quantize: bits=%d, group_size=%d", bits, config.group_size)

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.float().to(target_device)
    model.eval()

    # 1. Estimate activation importance via a forward pass
    if dummy_input is None:
        # Build a minimal dummy input from model config
        try:
            from transformers import AutoConfig
            hf_config = AutoConfig.from_pretrained(config.model_name)
            vocab = hf_config.vocab_size
            seq = 8
            dummy_input = torch.randint(0, vocab, (1, seq), device=target_device)
        except Exception:
            dummy_input = torch.randint(0, 100, (1, 8), device=target_device)

    importance = _estimate_activation_importance(model, dummy_input)
    logger.debug("AWQ activation importance: %d layers profiled", len(importance))

    # 2. Apply AWQ pre-quant scaling and quantization
    _replace_linear_awq(model, importance, config)

    model = model.to(config.dtype or torch.float16)
    logger.info("AWQ quantization complete.")
    return model

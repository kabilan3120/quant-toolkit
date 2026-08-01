"""AWQ (Activation-aware Weight Quantization) implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import torch


class AWQQuantizer:
    """AWQ quantizer for LLM weight quantization.

    Parameters
    ----------
    model : torch.nn.Module
        The model to quantize.
    config : QuantConfig
        Quantization configuration.
    """

    def __init__(self, model: "torch.nn.Module", config) -> None:
        self.model = model
        self.config = config
        self._scales: dict = {}

    def quantize(self) -> "torch.nn.Module":
        """Run AWQ quantization and return the quantized model."""
        from quant_toolkit.algorithms.awq_impl import awq_quantize_model
        return awq_quantize_model(self.model, self.config)

    def save(self, output_dir: str) -> None:
        """Save the quantized model to *output_dir*."""
        from quant_toolkit.utils.saver import save_quantized_model
        save_quantized_model(self.model, self.config, output_dir)

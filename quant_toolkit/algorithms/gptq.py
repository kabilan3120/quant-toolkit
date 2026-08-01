"""GPTQ (Generative Pre-trained Transformer Quantization) implementation.

Based on:
- "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"
  (Frantar et al., 2023)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import torch


class GPTQQuantizer:
    """GPTQ quantizer for LLM weight quantization.

    Parameters
    ----------
    model : torch.nn.Module
        The model to quantize (typically a causal-LM from HF).
    config : QuantConfig
        Quantization configuration.
    """

    def __init__(self, model: "torch.nn.Module", config) -> None:
        self.model = model
        self.config = config
        self._quantized_layers: list = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def quantize(self) -> "torch.nn.Module":
        """Run GPTQ quantization and return the quantized model."""
        from quant_toolkit.algorithms.gptq_impl import gptq_quantize_model
        return gptq_quantize_model(self.model, self.config)

    def save(self, output_dir: str) -> None:
        """Save the quantized model to *output_dir*."""
        from quant_toolkit.utils.saver import save_quantized_model
        save_quantized_model(self.model, self.config, output_dir)

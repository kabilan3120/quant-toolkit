"""Primary public API: the Quantizer class.

Orchestrates model loading → quantization → saving, with automatic
hardware detection and compatibility checks.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Union

import torch

from quant_toolkit.core.hardware import (
    backend_to_torch_device,
    detect_backend,
    get_backend_capabilities,
    require_backend,
)
from quant_toolkit.core.types import Backend, QuantConfig, QuantMethod, QuantResult

logger = logging.getLogger(__name__)


class Quantizer:
    """One-call LLM quantizer with hardware auto-detection.

    Usage::

        from quant_toolkit import Quantizer, detect_backend

        q = Quantizer("meta-llama/Llama-2-7b-hf", backend=detect_backend())
        q.quantize(method="gptq", bits=4, group_size=128)
        q.save("./models/llama-7b-gptq4")
        model, tok = q.load("./models/llama-7b-gptq4")

    All parameters have sensible defaults; you only need ``model_name_or_path``.
    """

    def __init__(
        self,
        model_name_or_path: str,
        backend: Optional[Union[Backend, str]] = None,
        device_map: str = "auto",
        dtype: Optional[str] = None,
        trust_remote_code: bool = False,
        max_seq_len: int = 2048,
    ) -> None:
        """Initialize and load the model.

        Parameters
        ----------
        model_name_or_path : str
            HF model id or local path.
        backend : Backend | str | None
            Hardware backend. Auto-detected if ``None``.
        device_map : str
            PyTorch/HF device map strategy.
        dtype : str | None
            Model dtype: ``"float16"``, ``"bfloat16"``, ``"float32"``.
        trust_remote_code : bool
        max_seq_len : int
        """
        self.model_name = model_name_or_path
        self.trust_remote_code = trust_remote_code
        self.max_seq_len = max_seq_len

        # --- backend resolution -------------------------------------------
        if backend is None:
            self.backend: Backend = detect_backend()
        elif isinstance(backend, str):
            self.backend = Backend(backend.lower())
        else:
            self.backend = backend  # type: ignore[assignment]

        require_backend(self.backend)
        self.torch_device = backend_to_torch_device(self.backend)
        self.capabilities = get_backend_capabilities(self.backend)
        logger.info(
            "Backend: %s (torch device=%s, capabilities=%s)",
            self.backend.value, self.torch_device, self.capabilities,
        )

        # --- load model ----------------------------------------------------
        self.dtype = dtype
        self.device_map = device_map
        self.model: Optional[torch.nn.Module] = None
        self.tokenizer = None
        self._last_result: Optional[QuantResult] = None
        self._load_model()

    # ------------------------------------------------------------------
    # Model I/O
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        from quant_toolkit.hf.integration import load_hf_model
        logger.info("Loading model: %s", self.model_name)
        self.model, self.tokenizer = load_hf_model(
            self.model_name,
            device_map=self.device_map,
            trust_remote_code=self.trust_remote_code,
            dtype=self.dtype,
            max_seq_len=self.max_seq_len,
        )

    # ------------------------------------------------------------------
    # Quantize
    # ------------------------------------------------------------------

    def quantize(
        self,
        method: Union[QuantMethod, str] = QuantMethod.GPTQ,
        bits: int = 4,
        group_size: int = 128,
        sym: bool = False,
        output_dir: Optional[str] = None,
        **kwargs,
    ) -> QuantResult:
        """Quantize the loaded model with the specified method.

        Parameters
        ----------
        method : QuantMethod | str
            One of ``"gptq"``, ``"awq"``, ``"smoothquant"``, ``"int8"``,
            ``"fp8"``, ``"rtn"``.
        bits : int — target bit-width (4 or 8 are most common).
        group_size : int — group size for group-wise quantization (128 is standard).
        sym : bool — symmetric vs asymmetric quantization.
        output_dir : str | None — save directory (optional).
        **kwargs — extra config forwarded to the algorithm.

        Returns
        -------
        QuantResult
        """
        start = time.time()
        if isinstance(method, str):
            method = QuantMethod(method.lower())

        caps = self.capabilities
        if not caps.get(method.value, False):
            logger.warning(
                "Backend %s may not fully support %s quantization. "
                "Proceeding, but results may vary.",
                self.backend.value, method.value,
            )

        # Build config
        config_kwargs = dict(
            method=method,
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=kwargs.get("desc_act", False),
            actorder=kwargs.get("actorder", True),
            damp=kwargs.get("damp", 0.01),
            zero_point=kwargs.get("zero_point", True),
            fp8_format=kwargs.get("fp8_format", "e4m3"),
            alpha=kwargs.get("alpha", 0.5),
            clip=kwargs.get("clip", True),
            static_groups=kwargs.get("static_groups", False),
            device_map=self.device_map,
            trust_remote_code=self.trust_remote_code,
            calibration_samples=kwargs.get("calibration_samples", 128),
            output_dir=output_dir or f"./quantized_{method.value}_{bits}bit",
            max_seq_len=self.max_seq_len,
            dtype=self.dtype,
            backend=self.backend,
        )
        config = QuantConfig(**config_kwargs)

        # Dispatch to algorithm -------------------------------------------
        algo_fn = {
            QuantMethod.GPTQ: self._run_gptq,
            QuantMethod.AWQ: self._run_awq,
            QuantMethod.SMOOTHQUANT: self._run_smoothquant,
            QuantMethod.INT8: self._run_int8,
            QuantMethod.FP8: self._run_fp8,
            QuantMethod.RTN: self._run_rtn,
            QuantMethod.INT4: self._run_int4,
        }[method]

        quantized_model = algo_fn(config)
        elapsed = time.time() - start
        logger.info("Quantization done in %.1fs", elapsed)

        # Save ------------------------------------------------------------
        if output_dir:
            from quant_toolkit.utils.saver import save_quantized_model, compute_model_size_mb, copy_tokenizer_if_available
            save_quantized_model(quantized_model, config, output_dir)
            copy_tokenizer_if_available(self.model_name, output_dir)
            size_mb = compute_model_size_mb(quantized_model)
            logger.info("Model saved to %s (%.1f MB)", output_dir, size_mb)

        self.model = quantized_model
        self._last_result = QuantResult(
            model_name=self.model_name,
            method=method.value,
            bits=bits,
            output_dir=output_dir or config.output_dir,
            size_mb=compute_model_size_mb(quantized_model) if (not output_dir and self.model is not None) else 0.0,
            success=True,
            metadata={"elapsed_s": round(elapsed, 2), "backend": self.backend.value},
        )
        return self._last_result

    # ------------------------------------------------------------------
    # Algorithm dispatchers
    # ------------------------------------------------------------------

    def _run_gptq(self, config: QuantConfig):
        from quant_toolkit.algorithms.gptq_impl import gptq_quantize_model
        return gptq_quantize_model(self.model, config)  # type: ignore[union-attr]

    def _run_awq(self, config: QuantConfig):
        from quant_toolkit.algorithms.awq_impl import awq_quantize_model
        return awq_quantize_model(self.model, config)  # type: ignore[union-attr]

    def _run_smoothquant(self, config: QuantConfig):
        from quant_toolkit.algorithms.smoothquant import smoothquant_quantize_model
        model_out, _ = smoothquant_quantize_model(self.model, config)  # type: ignore[union-attr]
        return model_out

    def _run_int8(self, config: QuantConfig):
        from quant_toolkit.algorithms.int8 import int8_quantize_model
        return int8_quantize_model(self.model, config)  # type: ignore[union-attr]

    def _run_fp8(self, config: QuantConfig):
        from quant_toolkit.algorithms.fp8 import fp8_quantize_model
        return fp8_quantize_model(self.model, config)  # type: ignore[union-attr]

    def _run_rtn(self, config: QuantConfig):
        from quant_toolkit.algorithms.rtn import rtn_quantize_model
        return rtn_quantize_model(self.model, config)  # type: ignore[union-attr]

    def _run_int4(self, config: QuantConfig):
        # Generic INT4 = GPTQ with bits=4
        config.method = QuantMethod.GPTQ
        config.bits = 4
        return self._run_gptq(config)

    # ------------------------------------------------------------------
    # Save / Load convenience
    # ------------------------------------------------------------------

    def save(self, output_dir: str) -> str:
        """Save the quantized model to *output_dir*."""
        from quant_toolkit.utils.saver import save_quantized_model, copy_tokenizer_if_available
        from quant_toolkit.core.types import QuantConfig
        if self.model is None:
            raise RuntimeError("No model loaded. Call quantize() first.")
        cfg = QuantConfig(
            method=QuantMethod.RTN,
            bits=getattr(self._last_result, "bits", 4),
            backend=self.backend,
            output_dir=output_dir,
            max_seq_len=self.max_seq_len,
            dtype=self.dtype,
        )
        save_quantized_model(self.model, cfg, output_dir)
        copy_tokenizer_if_available(self.model_name, output_dir)
        logger.info("Model saved to %s", output_dir)
        return output_dir

    @classmethod
    def load(
        cls,
        model_path: str,
        device_map: str = "auto",
        trust_remote_code: bool = False,
    ) -> tuple:
        """Load a quantized model from *model_path*.

        Returns
        -------
        (model, tokenizer)
        """
        from quant_toolkit.utils.saver import load_quantized_model
        return load_quantized_model(model_path, device=device_map, trust_remote_code=trust_remote_code)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        backend: str = "auto",
    ) -> str:
        """Generate text from a prompt using vLLM (if available) or HF."""
        if self.model is None:
            raise RuntimeError("No model loaded. Call quantize() first.")

        # Try vLLM first (faster)
        try:
            from quant_toolkit.vllm_utils import run_vllm_inference
            return run_vllm_inference(
                self._last_result.output_dir if self._last_result else self.model_name,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                backend=backend,
            )
        except ImportError:
            pass

        # Fallback: HF generate
        try:
            tokenizer = self.tokenizer or __import__("transformers").AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=self.trust_remote_code)
            inputs = tokenizer(prompt, return_tensors="pt").to(self.torch_device)
            with torch.no_grad():
                out = self.model.generate(  # type: ignore[union-attr]
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                )
            return tokenizer.decode(out[0], skip_special_tokens=True)
        except Exception as exc:
            raise RuntimeError(f"Generation failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Quantizer(model={self.model_name!r}, "
            f"backend={self.backend.value}, method={getattr(self._last_result, 'method', '?')})"
        )

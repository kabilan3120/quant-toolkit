"""vLLM inference helpers for quantized models."""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def run_vllm_inference(
    model_path: str,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    backend: str = "auto",
    gpu_memory_utilization: float = 0.9,
    max_model_len: Optional[int] = None,
) -> str:
    """Run batched inference with vLLM using a quantized model.

    vLLM natively supports GPTQ and AWQ models — it reads
    ``quantization_config.json`` automatically.

    Parameters
    ----------
    model_path : str
        Path to the quantized model directory.
    prompt : str
    max_new_tokens : int
    temperature : float
    top_p : float
    backend : str — "cuda", "rocm", "xpu", "cpu", or "auto"
    gpu_memory_utilization : float — fraction of GPU memory to use
    max_model_len : int | None — max sequence length

    Returns
    -------
    str — generated text
    """
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError("vllm required: pip install vllm") from exc

    logger.info("Launching vLLM with model=%s, backend=%s", model_path, backend)

    llm = LLM(
        model=model_path,
        quantization="auto",  # auto-detects from quantization_config.json
        dtype="auto",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        trust_remote_code=False,
        enforce_eager=False,
    )

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
    )

    outputs = llm.generate([prompt], sampling_params)
    result = outputs[0].outputs[0].text
    logger.info("vLLM generation complete. Output: %d chars.", len(result))
    return result


def get_vllm_engine(
    model_path: str,
    backend: str = "auto",
    **kwargs,
):
    """Return a persistent vLLM ``LLM`` engine for repeated inference."""
    from vllm import LLM
    logger.info("Creating persistent vLLM engine for %s", model_path)
    return LLM(model=model_path, quantization="auto", dtype="auto", trust_remote_code=False, **kwargs)


def check_vllm_compatibility(model_path: str) -> dict:
    """Check whether vLLM can load a quantized model.

    Returns a dict with ``compatible`` (bool) and ``reason`` (str).
    """
    try:
        from vllm import LLM
        # Quick load test
        LLM(model=model_path, quantization="auto", dtype="auto", trust_remote_code=False)
        return {"compatible": True, "reason": "vLLM loaded successfully"}
    except Exception as exc:
        return {"compatible": False, "reason": str(exc)}

"""SGLang integration: load quantized models and run inference."""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def run_sglang_inference(
    model_path: str,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    backend: str = "auto",
    tp_size: int = 1,
) -> str:
    """Run inference with SGLang using a quantized model.

    SGLang supports GPTQ and AWQ models natively.

    Parameters
    ----------
    model_path : str
    prompt : str
    max_new_tokens, temperature, top_p : generation params
    backend : str — "cuda", "rocm", "xpu", "cpu", or "auto"
    tp_size : int — tensor-parallel degree

    Returns
    -------
    str — generated text
    """
    try:
        from sglang import Engine, Runtime, Program
    except ImportError as exc:
        raise ImportError("sglang required: pip install sglang") from exc

    logger.info("Launching SGLang engine: model=%s, tp=%d", model_path, tp_size)

    runtime = Runtime(
        model_path=model_path,
        backend=backend,
        tp_size=tp_size,
        trust_remote_code=False,
    )
    engine = Engine(runtime=runtime)

    sampling_kwargs = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    result = engine.generate(prompt, **sampling_kwargs)
    logger.info("SGLang generation complete.")
    return result


def get_sglang_engine(
    model_path: str,
    backend: str = "auto",
    tp_size: int = 1,
    **kwargs,
):
    """Return a persistent SGLang engine for repeated inference."""
    from sglang import Runtime, Engine
    runtime = Runtime(
        model_path=model_path,
        backend=backend,
        tp_size=tp_size,
        trust_remote_code=False,
        **kwargs,
    )
    return Engine(runtime=runtime)


def check_sglang_compatibility(model_path: str) -> dict:
    """Check whether SGLang can load a quantized model."""
    try:
        from sglang import Runtime
        # Quick runtime creation test
        Runtime(model_path=model_path, backend="auto")
        return {"compatible": True, "reason": "SGLang runtime initialized successfully"}
    except Exception as exc:
        return {"compatible": False, "reason": str(exc)}

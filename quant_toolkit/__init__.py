"""QuantToolkit — a production-ready LLM quantization toolkit.

Supports GPTQ, AWQ, SMOOTHQUANT, INT8, FP8, and INT4 quantization across
NVIDIA CUDA, AMD ROCm, Huawei Ascend, Intel XPU, and CPU (Intel / AMD / Apple)
backends. Works with HuggingFace, vLLM, and SGLang.

Quick start::

    from quant_toolkit import Quantizer, detect_backend

    backend = detect_backend()
    q = Quantizer("meta-llama/Llama-2-7b-hf", backend=backend)

    # GPTQ quantize to 4-bit
    q.quantize(method="gptq", bits=4, group_size=128)

    # Save and reload for inference
    q.save("./models/llama-7b-gptq4")
    loaded = q.load("./models/llama-7b-gptq4")

"""

from __future__ import annotations

__version__ = "0.1.0"

# Safe to import without torch / transformers installed
from quant_toolkit.core.types import (
    Backend,
    QuantConfig,
    QuantMethod,
    QuantResult,
)
from quant_toolkit.core.hardware import (
    detect_backend,
    require_backend,
    get_backend_capabilities,
    backend_to_torch_device,
)

__all__ = [
    "__version__",
    "Backend",
    "QuantConfig",
    "QuantMethod",
    "QuantResult",
    "detect_backend",
    "require_backend",
    "get_backend_capabilities",
    "backend_to_torch_device",
]

def __getattr__(name: str):
    """Lazy import: load heavy modules only when actually accessed."""
    _lazy = {
        "Quantizer": "quant_toolkit.core.quantizer",
    }
    if name in _lazy:
        import importlib
        mod = importlib.import_module(_lazy[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Example 3: Multi-backend quantization benchmark.

Runs all quantization methods on the same small model and compares
method/size/backend capability.

Usage::

    python examples/03_multi_backend.py
"""

import logging

from quant_toolkit import Quantizer, detect_backend
from quant_toolkit.core.types import QuantMethod

logging.basicConfig(level=logging.INFO)


MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
METHODS = [
    (QuantMethod.RTN,     {"bits": 4, "group_size": 32}),
    (QuantMethod.GPTQ,    {"bits": 4, "group_size": 32}),
    (QuantMethod.AWQ,     {"bits": 4, "group_size": 32}),
    (QuantMethod.SMOOTHQUANT, {"bits": 8, "group_size": 64}),
    (QuantMethod.INT8,    {"bits": 8, "group_size": 0}),
    (QuantMethod.FP8,     {"bits": 8, "group_size": 0, "fp8_format": "e4m3"}),
]


def main():
    backend = detect_backend()
    print(f"\n=== Backend: {backend.value} ===\n")
    caps = backend  # noqa
    from quant_toolkit.core.hardware import get_backend_capabilities
    print(f"Capabilities: {get_backend_capabilities(backend)}\n")

    for method, kwargs in METHODS:
        from quant_toolkit.core.types import QuantConfig
        cfg = QuantConfig(method=method, **kwargs, output_dir=f"bench_{method.value}")
        try:
            q = Quantizer(MODEL, backend=backend, device_map="cpu")
            result = q.quantize(**kwargs, output_dir=f"bench_{method.value}")
            status = "✓"
        except Exception as exc:
            status = f"✗ ({exc!r})"
        print(f"  {method.value:15s} {kwargs['bits']}-bit : {status}")


if __name__ == "__main__":
    main()

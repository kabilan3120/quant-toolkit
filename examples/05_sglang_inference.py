"""Example 5: Run inference with SGLang on an AWQ-quantized model.

Usage::

    python examples/02_awq_quant.py
    python examples/05_sglang_inference.py

Requires: pip install quant-toolkit[sglang]
"""

from quant_toolkit.sglang_utils import run_sglang_inference


def main():
    model_path = "./quantized_awq4"

    try:
        output = run_sglang_inference(
            model_path=model_path,
            prompt="What is AWQ quantization?",
            max_new_tokens=64,
            temperature=0.5,
        )
        print("Output:\n", output)
    except ImportError as exc:
        print(f"SGLang not available: {exc}")
        print("Install with: pip install sglang")


if __name__ == "__main__":
    main()

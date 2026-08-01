"""Example 4: Run inference with vLLM on a GPTQ-quantized model.

Usage::

    # First quantize (GPU required for vLLM)
    python examples/01_basic_gptq.py

    # Then run inference with vLLM
    python examples/04_vllm_inference.py

Requires: pip install quant-toolkit[vllm]
"""

from quant_toolkit.vllm_utils import run_vllm_inference


def main():
    model_path = "./quantized_gptq4"

    prompt = "Explain quantization in one short sentence."

    try:
        output = run_vllm_inference(
            model_path=model_path,
            prompt=prompt,
            max_new_tokens=80,
            temperature=0.7,
            gpu_memory_utilization=0.8,
        )
        print("Output:\n", output)
    except ImportError as exc:
        print(f"vLLM not available: {exc}")
        print("Install with: pip install vllm")


if __name__ == "__main__":
    main()

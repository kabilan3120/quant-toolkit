"""Example 1: GPTQ 4-bit quantization end-to-end.

Usage::

    python examples/01_basic_gptq.py

Requires: torch, transformers, quant-toolkit
"""

from quant_toolkit import Quantizer, detect_backend


def main():
    backend = detect_backend()
    print(f"Detected backend: {backend.value}")

    q = Quantizer(
        "hf-internal-testing/tiny-random-LlamaForCausalLM",
        backend=backend,
        device_map="cpu",  # use "cuda" on GPU machines
    )

    result = q.quantize(
        method="gptq",
        bits=4,
        group_size=128,
        sym=False,
        output_dir="./quantized_gptq4",
    )
    print(f"Result: {result}")

    # Save + reload
    saved = q.save("./quantized_gptq4")
    print(f"Saved to: {saved}")

    model, tokenizer = Quantizer.load("./quantized_gptq4")
    print("Reloaded successfully.")
    print(f"Reloaded model type: {type(model).__name__}")


if __name__ == "__main__":
    main()

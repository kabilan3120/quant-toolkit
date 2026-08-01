"""Example 2: AWQ 4-bit quantization end-to-end.

Usage::

    python examples/02_awq_quant.py
"""

from quant_toolkit import Quantizer, detect_backend


def main():
    backend = detect_backend()

    q = Quantizer(
        "hf-internal-testing/tiny-random-LlamaForCausalLM",
        backend=backend,
        device_map="cpu",
    )

    result = q.quantize(
        method="awq",
        bits=4,
        group_size=128,
        output_dir="./quantized_awq4",
    )
    print(f"AWQ quantized: {result}")

    saved = q.save("./quantized_awq4")

    model, tok = Quantizer.load(saved)
    print("Reloaded AWQ model OK.")


if __name__ == "__main__":
    main()

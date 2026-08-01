"""CLI entry point: ``quant-toolkit`` command."""

from __future__ import annotations

import argparse
import logging
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="quant-toolkit",
        description="QuantToolkit — quantize and run LLMs on any hardware.",
    )
    parser.add_argument("--version", action="version", version="quant-toolkit 0.1.0")
    sub = parser.add_subparsers(dest="command")

    # quantize -----------------------------------------------------------------
    p_quant = sub.add_parser("quantize", help="Quantize a model")
    p_quant.add_argument("model", help="HF model id or local path")
    p_quant.add_argument("--method", default="gptq", choices=["gptq", "awq", "smoothquant", "int8", "fp8", "rtn"])
    p_quant.add_argument("--bits", type=int, default=4)
    p_quant.add_argument("--group-size", type=int, default=128)
    p_quant.add_argument("--sym", action="store_true")
    p_quant.add_argument("--output", required=True)
    p_quant.add_argument("--backend", default=None)
    p_quant.add_argument("--device-map", default="auto")
    p_quant.add_argument("--dtype", default=None)
    p_quant.add_argument("--max-seq-len", type=int, default=2048)

    # generate -----------------------------------------------------------------
    p_gen = sub.add_parser("generate", help="Run inference on a quantized model")
    p_gen.add_argument("model", help="Path to quantized model directory")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--max-new-tokens", type=int, default=128)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--top-p", type=float, default=0.9)

    # detect -------------------------------------------------------------------
    p_det = sub.add_parser("detect", help="Detect and report the available hardware backend")
    p_det.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return 0

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command == "detect":
        return _cmd_detect(args)
    if args.command == "quantize":
        return _cmd_quantize(args)
    if args.command == "generate":
        return _cmd_generate(args)

    return 0


def _cmd_detect(args) -> int:
    from quant_toolkit import detect_backend, get_backend_capabilities
    backend = detect_backend()
    caps = get_backend_capabilities(backend)
    print(f"Backend:   {backend.value}")
    print(f"Capabilities: {caps}")
    return 0


def _cmd_quantize(args) -> int:
    from quant_toolkit import Quantizer
    logging.getLogger().setLevel(logging.INFO)
    q = Quantizer(
        args.model,
        backend=args.backend,
        device_map=args.device_map,
        dtype=args.dtype,
        max_seq_len=args.max_seq_len,
    )
    result = q.quantize(
        method=args.method,
        bits=args.bits,
        group_size=args.group_size,
        sym=args.sym,
        output_dir=args.output,
    )
    if result.success:
        print(f"✓ Quantized model saved to: {result.output_dir}")
        return 0
    print(f"✗ Quantization failed: {result.error}", file=sys.stderr)
    return 1


def _cmd_generate(args) -> int:
    from quant_toolkit import Quantizer
    model, tok = Quantizer.load(args.model)
    inputs = tok(args.prompt, return_tensors="pt")
    with __import__("torch").no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
    text = tok.decode(out[0], skip_special_tokens=True)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

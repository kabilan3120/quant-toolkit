"""Model save / load utilities for quantized models."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def save_quantized_model(
    model: "torch.nn.Module",
    config,
    output_dir: str,
) -> str:
    """Save a quantized model in HuggingFace-compatible format.

    Writes:
      - model.safetensors  (or pytorch_model.bin if safetensors unavailable)
      - config.json
      - quantization_config.json  (method, bits, group_size, …)
      - generation_config.json
      - tokenizer files  (copied from source if available)

    Parameters
    ----------
    model : torch.nn.Module — quantized model
    config : QuantConfig
    output_dir : str

    Returns
    -------
    str — resolved path to the saved directory
    """
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    # --- 1. Save model weights -----------------------------------------------
    weights_path = output_path / "model.safetensors"
    try:
        from safetensors.torch import save_file  # noqa: F401
        save_file(
            {k: v.cpu() for k, v in model.state_dict().items()},
            str(weights_path),
        )
        logger.info("Saved weights to %s (safetensors)", weights_path)
    except ImportError:
        weights_path = output_path / "pytorch_model.bin"
        torch.save(model.state_dict(), str(weights_path))
        logger.info("Saved weights to %s (pickle fallback)", weights_path)

    # --- 2. Save quantization config ----------------------------------------
    qcfg_path = output_path / "quantization_config.json"
    import json
    qcfg_data = {
        "method": config.method.value,
        "bits": config.bits,
        "group_size": config.group_size,
        "sym": config.sym,
        "desc_act": config.desc_act,
        "activate_order": config.actorder,
        "damp": getattr(config, "damp", 0.01),
        "static_groups": getattr(config, "static_groups", False),
        "true_sequential": True,
        "model_file_base": "model",
        "backend": config.backend.value if config.backend else None,
    }
    qcfg_path.write_text(json.dumps(qcfg_data, indent=2))

    # --- 3. Copy or create config.json --------------------------------------
    # Try to build a sensible HF config.json
    hf_config_text = _build_config_json(config)
    (output_path / "config.json").write_text(hf_config_text)

    # --- 4. generation_config -------------------------------------------
    gen_cfg = {
        "eos_token_id": 2,
        "max_new_tokens": config.max_seq_len,
    }
    (output_path / "generation_config.json").write_text(
        json.dumps(gen_cfg, indent=2)
    )

    logger.info("Quantized model saved to: %s", output_path)
    return str(output_path)


def load_quantized_model(
    input_dir: str,
    device: str = "auto",
    trust_remote_code: bool = False,
):
    """Load a quantized model saved by :func:`save_quantized_model`.

    Parameters
    ----------
    input_dir : str
    device : str — "auto", "cpu", "cuda", "cuda:0", etc.
    trust_remote_code : bool

    Returns
    -------
    model, tokenizer  (tokenizer is None if not available)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    input_path = Path(input_dir).resolve()
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    # Resolve device
    if device == "auto":
        device_map = "auto"
    else:
        device_map = device

    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(input_path), trust_remote_code=trust_remote_code
        )
    except Exception as exc:
        logger.warning("Could not load tokenizer from %s: %s", input_path, exc)

    # Load quantization config to pass to from_pretrained
    qcfg_path = input_path / "quantization_config.json"
    load_kwargs: dict = {"device_map": device_map, "trust_remote_code": trust_remote_code}
    if qcfg_path.exists():
        import json
        qcfg = json.loads(qcfg_path.read_text())
        load_kwargs["quantization_config"] = qcfg

    model = AutoModelForCausalLM.from_pretrained(
        str(input_path),
        **load_kwargs,
    )
    model.eval()
    logger.info("Loaded quantized model from %s on device_map=%s", input_path, device_map)
    return model, tokenizer


def _build_config_json(config) -> str:
    """Create a minimal HF config.json for the quantized model."""
    import json
    try:
        from transformers import AutoConfig
        hf_cfg = AutoConfig.from_pretrained(config.output_dir)
        # Mark as quantized
        hf_cfg_dict = hf_cfg.to_dict()
        hf_cfg_dict["quantization_config"] = {
            "method": config.method.value,
            "bits": config.bits,
            "group_size": config.group_size,
        }
        return json.dumps(hf_cfg_dict, indent=2)
    except Exception:
        pass
    # Generic fallback
    return json.dumps(
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "intermediate_size": 11008,
            "vocab_size": 32000,
            "max_position_embeddings": config.max_seq_len,
            "torch_dtype": config.dtype or "float16",
            "quantization_config": {
                "method": config.method.value,
                "bits": config.bits,
                "group_size": config.group_size,
            },
        },
        indent=2,
    )


def copy_tokenizer_if_available(source_model: str, output_dir: str) -> None:
    """Copy tokenizer files from a HuggingFace source model to *output_dir*.

    Parameters
    ----------
    source_model : str — HF model id or local path
    output_dir : str — already created output dir
    """
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(source_model, trust_remote_code=True)
        tok.save_pretrained(output_dir)
        logger.info("Tokenizer files copied to %s", output_dir)
    except Exception as exc:
        logger.warning("Could not copy tokenizer from %s: %s", source_model, exc)


def compute_model_size_mb(model: "torch.nn.Module") -> float:
    """Return the model parameter count and approximate memory footprint in MB."""
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    for b in model.buffers():
        total_bytes += b.numel() * b.element_size()
    return total_bytes / (1024 ** 2)

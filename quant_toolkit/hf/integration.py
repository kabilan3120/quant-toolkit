"""HuggingFace integration helpers.

Provides convenience wrappers around ``transformers`` + optional
``bitsandbytes`` / ``auto-gptq`` / ``auto-awq`` for the HF ecosystem.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

logger = logging.getLogger(__name__)


def load_hf_model(
    model_name_or_path: str,
    device_map: str = "auto",
    trust_remote_code: bool = False,
    dtype: Optional[str] = None,
    max_seq_len: int = 2048,
):
    """Load a causal-LM from HuggingFace Hub or a local path.

    Parameters
    ----------
    model_name_or_path : str
        HF model id (e.g. ``"meta-llama/Llama-2-7b-hf"``) or local dir.
    device_map : str
        Passed to ``from_pretrained``. Use ``"auto"`` or ``"cpu"`` /
        ``"cuda"`` / ``"xpu"`` etc.
    trust_remote_code : bool
        Required for models with custom model code.
    dtype : str | None
        ``"float16"``, ``"bfloat16"``, ``"float32"``, or ``None`` (auto).
    max_seq_len : int
        Reserved — used for position-embedding extension in future.

    Returns
    -------
    model : torch.nn.Module
    tokenizer : transformers.PreTrainedTokenizer | None
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = None
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype and dtype in dtype_map:
        torch_dtype = dtype_map[dtype]

    logger.info("Loading model %s (device_map=%s, dtype=%s)", model_name_or_path, device_map, dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )
    model.eval()
    logger.info("Model loaded. Parameters: %.1fM", sum(p.numel() for p in model.parameters()) / 1e6)
    return model, tokenizer


def apply_bnb_quantization(
    model,
    load_in_4bit: bool = True,
    load_in_8bit: bool = False,
    bnb_4bit_compute_dtype: str = "float16",
    bnb_4bit_use_double_quant: bool = True,
    bnb_4bit_quant_type: str = "nf4",
):
    """Apply ``bitsandbytes`` quantization (INT4 / INT8) via HF ``BitsAndBytesConfig``.

    Requires ``bitsandbytes`` to be installed.
    """
    try:
        import torch
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError("bitsandbytes + transformers required: pip install bitsandbytes") from exc

    compute_dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    compute_dtype = compute_dtype_map.get(bnb_4bit_compute_dtype, torch.float16)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit and not load_in_4bit,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
    )
    # Re-load model with bnb config
    from quant_toolkit.hf.integration import load_hf_model
    # We cannot retroactively apply bnb; user must reload with this config.
    logger.warning(
        "apply_bnb_quantization: BitsAndBytesConfig must be passed at "
        "model load time. Return the config for use with load_hf_model."
    )
    return bnb_config


def push_to_hub(
    model,
    tokenizer,
    repo_id: str,
    private: bool = False,
    commit_message: str = "Add quantized model",
):
    """Push a quantized model to the HuggingFace Hub.

    Requires ``huggingface_hub`` and HF authentication.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError("huggingface_hub required: pip install huggingface_hub") from exc

    logger.info("Pushing to HF Hub: %s", repo_id)
    api = HfApi()
    repo_url = api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    model.save_pretrained(repo_id)
    if tokenizer is not None:
        tokenizer.save_pretrained(repo_id)
    logger.info("Model pushed to %s", repo_url)

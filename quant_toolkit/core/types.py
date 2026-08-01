"""Core type definitions for QuantToolkit."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Backend(str, Enum):
    """Supported hardware backends."""

    CUDA = "cuda"
    ROCM = "rocm"
    ASCEND = "ascend"
    XPU = "xpu"
    CPU_INTEL = "cpu_intel"
    CPU_AMD = "cpu_amd"
    CPU_APPLE = "cpu_apple"
    CPU = "cpu"  # generic fallback


class QuantMethod(str, Enum):
    """Quantization methods supported by the toolkit."""

    GPTQ = "gptq"
    AWQ = "awq"
    SMOOTHQUANT = "smoothquant"
    INT8 = "int8"
    FP8 = "fp8"
    INT4 = "int4"  # generic 4-bit (maps to GPTQ/AWQ internals)
    RTN = "rtn"  # round-to-nearest (no training data needed)


@dataclass
class QuantConfig:
    """Configuration for a single quantization run."""

    method: QuantMethod = QuantMethod.GPTQ
    bits: int = 4
    group_size: int = 128
    sym: bool = False  # symmetric (True) vs asymmetric (False)
    desc_act: bool = False  # per-channel activation quantization (GPTQ)
    actorder: bool = True  # activation-order (group ordering by activation magnitude)
    dummy_input: Optional[list] = None  # dummy tensors for calibration
    calibration_samples: int = 128  # number of calibration samples
    device_map: str = "auto"
    trust_remote_code: bool = False
    # AWQ-specific
    zero_point: bool = True
    # FP8-specific
    fp8_format: str = "e4m3"
    # SmoothQuant-specific
    alpha: float = 0.5
    # Backend override (auto-detected if None)
    backend: Optional[Backend] = None
    # Output
    output_dir: str = "./quantized_model"
    save_safetensors: bool = True
    # gptq-model-creator extras
    damp: float = 0.01  # dampening factor for GPTQ
    static_groups: bool = False
    # AWQ clipping
    clip: bool = True
    # vLLM / SGLang inference options stored for later use
    max_seq_len: int = 2048
    dtype: Optional[str] = None  # "float16", "bfloat16", None = auto


@dataclass
class QuantResult:
    """Outcome of a quantization run."""

    model_name: str
    method: str
    bits: int
    output_dir: str
    size_mb: float = 0.0
    success: bool = True
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)

# QuantToolkit

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D1.13-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

> **Production-ready LLM quantization toolkit** · GPTQ · AWQ · SmoothQuant · INT8 · FP8 · RTN
>
> Run 2-8× smaller, 2-4× faster across **NVIDIA CUDA · AMD ROCm · Huawei Ascend · Intel XPU · Intel/AMD CPU · Apple Silicon**.

---

## Why QuantToolkit?

| Problem | Solution |
|---|---|
| Quantization libraries are scattered and inconsistent | One unified API across all major algorithms and hardware backends |
| vLLM / SGLang need specific config files | Auto-generates HuggingFace-compatible `quantization_config.json` |
| Switching hardware means rewriting code | `Backend` enum + auto-detection handles it transparently |
| Tooling assumes you're on an NVIDIA GPU | First-class support for AMD, Huawei, Intel, and Apple CPUs too |

## Features

| Method | Bits | Calibration | Best for |
|---|---|---|---|
| **GPTQ** | 2-8 | Yes (recommended) | NVIDIA, AMD, Intel — maximum accuracy at low bits |
| **AWQ** | 2-8 | Optional | NVIDIA, AMD, Intel — fast, good 4-bit quality |
| **SmoothQuant** | 8 | Recommended | All backends — INT8 without accuracy loss |
| **INT8** | 8 | Optional | All backends — simple, fast |
| **FP8** | 8 | No | NVIDIA H100+, AMD MI300+, Ascend, Intel XPU |
| **RTN** | 2-8 | No | All backends — zero-calibration baseline |

**Inference:** HuggingFace `transformers`, **vLLM**, **SGLang** — same saved model, zero extra setup.

## Installation

### CPU only — base install
```bash
pip install quant-toolkit
```
### NVIDIA CUDA (GPTQ + AWQ + vLLM)
```bash
pip install quant-toolkit[all]
```
### Or pick what you need
```bash
pip install quant-toolkit[gptq,awq]   # quantization algorithms
pip install quant-toolkit[vllm]       # vLLM inference
pip install quant-toolkit[sglang]     # SGLang inference
```

> **Hardware setup:** see [docs/INSTALL.md](docs/INSTALL.md) for AMD ROCm, Huawei Ascend, Intel XPU, and Apple Silicon.

## Quick start

```python
from quant_toolkit import Quantizer, detect_backend

# Auto-detect your hardware
backend = detect_backend()
print(f"Backend: {backend.value}")

# Load a model
q = Quantizer(
    "meta-llama/Llama-2-7b-hf",
    backend=backend,
    device_map="auto",
    dtype="float16",
)

# GPTQ 4-bit quantization
result = q.quantize(
    method="gptq",
    bits=4,
    group_size=128,
    sym=False,
    output_dir="./models/llama-7b-gptq4",
)
print(f"Saved: {result.output_dir} — {result.size_mb:.1f} MB  in {result.metadata['elapsed_s']}s")

# Reload
model, tokenizer = Quantizer.load("./models/llama-7b-gptq4")

# Run inference (vLLM if installed, else HF Transformers)
output = q.generate(
    prompt="The meaning of life is",
    max_new_tokens=64,
    temperature=0.7,
)
print(output)
```

### CLI

```bash
# Hardware detection
quant-toolkit detect --verbose

# Quantize a model
quant-toolkit quantize meta-llama/Llama-2-7b-hf \
  --method gptq --bits 4 --group-size 128 --sym \
  --output ./models/llama-7b-gptq4

# Benchmark: try all methods on the same model
quant-toolkit quantize meta-llama/Llama-2-7b-hf \
  --method rtn --bits 4 --output ./models/llama-7b-rtn4

# Inference
quant-toolkit generate ./models/llama-7b-gptq4 \
  --prompt "Explain quantization in one sentence." \
  --max-new-tokens 128
```

## API

### `detect_backend()`

```python
from quant_toolkit import detect_backend, get_backend_capabilities

backend = detect_backend()
# → Backend.CUDA | Backend.ROCM | Backend.ASCEND |
#   Backend.XPU | Backend.CPU_INTEL | Backend.CPU_AMD | Backend.CPU_APPLE

caps = get_backend_capabilities(backend)
# → {"gptq": True, "awq": True, "fp8": True, "int8": True, ...}
```

### `Quantizer`

```python
from quant_toolkit.core.types import Backend

q = Quantizer(
    model_name_or_path="hf-internal-testing/tiny-random-LlamaForCausalLM",
    backend=Backend.CUDA,     # or None = auto-detect
    device_map="auto",
    dtype="float16",          # "float16" | "bfloat16" | "float32" | None
    max_seq_len=2048,
    trust_remote_code=False,  # required for some models
)
```

### `q.quantize(...)`

```python
result = q.quantize(
    method="gptq",           # "gptq" | "awq" | "smoothquant" |
                             # "int8" | "fp8" | "rtn"
    bits=4,                  # 2, 3, 4, 8
    group_size=128,          # 32, 64, 128, -1 = per-tensor
    sym=False,               # symmetric vs asymmetric
    output_dir="./out",      # save after quantize (optional)

    # GPTQ-specific
    desc_act=False,          # per-channel activation order (slower, more accurate)
    actorder=True,           # reorder columns by Hessian diagonal magnitude
    damp=0.01,               # Hessian dampening factor
    static_groups=False,

    # AWQ-specific
    zero_point=True,
    clip=True,

    # FP8-specific
    fp8_format="e4m3",       # "e4m3" or "e5m2"

    # SmoothQuant-specific
    alpha=0.5,               # 0 = pure activation smooth, 1 = pure weight smooth

    # General
    calibration_samples=128, # calibration dataset size
)
```

Returns `QuantResult(model_name, method, bits, output_dir, size_mb, success, error, metadata)`.

### Save / Reload

```python
q.save("./my-model")
model, tokenizer = Quantizer.load("./my-model")
```

The save format is **HuggingFace-native** — drop-in compatible with:

- `transformers.AutoModelForCausalLM.from_pretrained(dir)`
- `vllm.LLM(model=dir, quantization="auto")`
- `sglang.Runtime(model_path=dir)`

### vLLM inference

```python
from quant_toolkit.vllm_utils import run_vllm_inference

text = run_vllm_inference(
    model_path="./models/llama-7b-gptq4",
    prompt="The meaning of life is",
    max_new_tokens=64,
    temperature=0.7,
    gpu_memory_utilization=0.9,
)
```

### SGLang inference

```python
from quant_toolkit.sglang_utils import run_sglang_inference

text = run_sglang_inference(
    model_path="./models/llama-7b-awq4",
    prompt="What is AWQ?",
    max_new_tokens=64,
    tp_size=1,    # tensor-parallel degree
)
```

## Hardware compatibility

| Backend | GPTQ | AWQ | INT8 | FP8 | SmoothQuant | RTN |
|---|---|---|---|---|---|---|
| NVIDIA CUDA | ✅ | ✅ | ✅ | ✅ H100+ | ✅ | ✅ |
| AMD ROCm | ✅ | ✅ | ✅ | ✅ MI300+ | ✅ | ✅ |
| Huawei Ascend | ⚠️ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Intel XPU | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Intel CPU | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ |
| AMD CPU | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ |
| Apple Silicon | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ |

## Project structure

```
quant_toolkit/
├── quant_toolkit/
│   ├── __init__.py           # lazy public API
│   ├── config.py             # env-var config (QTK_*)
│   ├── cli.py                # quant-toolkit CLI
│   ├── core/
│   │   ├── types.py          # Backend, QuantMethod, QuantConfig, QuantResult
│   │   ├── hardware.py       # detect_backend, require_backend, capabilities
│   │   └── quantizer.py      # Quantizer — main entry point
│   ├── algorithms/
│   │   ├── gptq.py / gptq_impl.py    # GPTQ (Hessian correction)
│   │   ├── awq.py / awq_impl.py      # AWQ (act-importance, pre-quant scale)
│   │   ├── int8.py                   # Static INT8 (per-tensor / per-group)
│   │   ├── fp8.py                    # FP8 E4M3 / E5M2
│   │   ├── smoothquant.py            # SmoothQuant
│   │   └── rtn.py                    # Round-to-Nearest (zero-calibration)
│   ├── hf/integration.py    # load_hf_model, BitsAndBytesConfig, push_to_hub
│   ├── vllm_utils/          # run_vllm_inference, check_vllm_compatibility
│   ├── sglang_utils/        # run_sglang_inference, check_sglang_compatibility
│   └── utils/saver.py       # save_quantized_model, load_quantized_model
├── tests/test_quant_toolkit.py
├── examples/
│   ├── 01_basic_gptq.py
│   ├── 02_awq_quant.py
│   ├── 03_multi_backend.py
│   ├── 04_vllm_inference.py
│   └── 05_sglang_inference.py
├── docs/INSTALL.md
├── pyproject.toml
├── CHANGELOG.md
└── LICENSE                # Apache-2.0
```

## Development

```bash
git clone https://github.com/YOUR_USER/quant-toolkit
cd quant-toolkit
pip install -e ".[dev]"
pytest tests/ -v -m "not slow"  # fast unit tests only
pytest tests/ -v -m slow         # end-to-end (downloads tiny model)
```

Or pick a preset:
```bash
pip install -e ".[cpu]"       # no extras, CPU only
pip install -e ".[gptq,awq]" # NVIDIA / AMD GPU quantization
pip install -e ".[vllm]"      # fast vLLM inference
pip install -e ".[all]"       # everything
```

## Contributing

PRs welcome. Please open an issue first for larger changes. Run `ruff check .` and `pytest tests/ -v` before submitting.

## License

Apache-2.0 — see [LICENSE](LICENSE).

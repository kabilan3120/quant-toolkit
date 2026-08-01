# Changelog

All notable changes to QuantToolkit are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] — 2026-08-01

### Added

- Core quantization algorithms: GPTQ, AWQ, SmoothQuant, INT8, FP8, RTN
- Hardware detection: NVIDIA CUDA, AMD ROCm, Huawei Ascend, Intel XPU, Intel CPU, AMD CPU, Apple Silicon
- HuggingFace integration: load, save, push-to-hub, BitsAndBytesConfig helper
- vLLM & SGLang inference helpers with compatibility checks
- CLI: `quant-toolkit detect / quantize / generate`
- Save/load in HF-compatible format (safetensors + quantization_config.json)
- Test suite (unit + slow integration + CLI smoke tests)
- 5 examples covering GPTQ, AWQ, multi-backend, vLLM, and SGLang
- pyproject.toml with optional extras: gptq, awq, bnb, vllm, sglang, all, dev, cpu
- `.env.example`, `CHANGELOG.md`, `LICENSE`, `README.md`

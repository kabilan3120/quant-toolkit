"""Test suite for QuantToolkit.

Run with::

    pytest tests/ -v

Markers:
    gpu       — requires CUDA / ROCm device (skipped on CPU-only)
    slow      — end-to-end (downloads a small model)
"""

from __future__ import annotations

import logging
import math
import platform

import pytest
import torch

from quant_toolkit.core.hardware import (
    _check_ascend,
    _check_cuda,
    _check_rocm,
    _check_xpu,
    backend_to_torch_device,
    detect_backend,
    get_backend_capabilities,
    require_backend,
)
from quant_toolkit.core.types import Backend, QuantConfig, QuantMethod, QuantResult
from quant_toolkit.algorithms.gptq_impl import (
    _quantize_weight,
    _replace_linear_with_quantized,
)


# ---------------------------------------------------------------------------
# Hardware detection (no GPU required)
# ---------------------------------------------------------------------------

class TestHardwareDetection:

    def test_detect_backend_returns_enum(self):
        b = detect_backend()
        assert isinstance(b, Backend)

    def test_cpu_fallback_on_no_gpu(self):
        # Should never return None
        assert detect_backend() is not None

    def test_require_cuda_raises_without_device(self):
        if _check_cuda():
            pytest.skip("CUDA device present — cannot test missing-device path")
        with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
            require_backend(Backend.CUDA)

    def test_require_rocm_raises_without_device(self):
        if _check_rocm():
            pytest.skip("ROCm device present")
        with pytest.raises(RuntimeError, match="AMD ROCm"):
            require_backend(Backend.ROCM)

    def test_require_ascend_raises_without_device(self):
        if _check_ascend():
            pytest.skip("Ascend device present")
        with pytest.raises(RuntimeError, match="Ascend"):
            require_backend(Backend.ASCEND)

    def test_require_xpu_raises_without_device(self):
        if _check_xpu():
            pytest.skip("XPU device present")
        with pytest.raises(RuntimeError, match="XPU"):
            require_backend(Backend.XPU)

    def test_backend_to_torch_device(self):
        assert backend_to_torch_device(Backend.CUDA) == "cuda"
        assert backend_to_torch_device(Backend.ROCM) == "cuda"
        assert backend_to_torch_device(Backend.XPU) == "xpu"
        assert backend_to_torch_device(Backend.ASCEND) == "npu"
        assert backend_to_torch_device(Backend.CPU_APPLE) == "cpu"
        assert backend_to_torch_device(Backend.CPU_INTEL) == "cpu"

    def test_cpu_backend_never_raises(self):
        require_backend(Backend.CPU_INTEL)  # should not raise
        require_backend(Backend.CPU_AMD)
        require_backend(Backend.CPU_APPLE)
        require_backend(Backend.CPU)


# ---------------------------------------------------------------------------
# Backend capabilities
# ---------------------------------------------------------------------------

class TestBackendCapabilities:

    def test_cuda_capabilities(self):
        caps = get_backend_capabilities(Backend.CUDA)
        assert caps["gptq"] is True
        assert caps["awq"] is True
        assert caps["fp8"] is True
        assert caps["rtn"] is True

    def test_cpu_capabilities(self):
        caps = get_backend_capabilities(Backend.CPU_INTEL)
        assert caps["rtn"] is True
        assert caps["int8"] is True
        assert caps["smoothquant"] is True


# ---------------------------------------------------------------------------
# Type definitions
# ---------------------------------------------------------------------------

class TestTypes:

    def test_quant_config_defaults(self):
        cfg = QuantConfig()
        assert cfg.bits == 4
        assert cfg.group_size == 128
        assert cfg.sym is False
        assert cfg.method == QuantMethod.GPTQ

    def test_quant_config_custom(self):
        cfg = QuantConfig(method="awq", bits=8, group_size=64, sym=True)
        assert cfg.method == QuantMethod.AWQ
        assert cfg.bits == 8
        assert cfg.sym is True

    def test_quant_result(self):
        r = QuantResult(model_name="m", method="gptq", bits=4, output_dir="/tmp/out")
        assert r.success is True
        assert r.error is None


# ---------------------------------------------------------------------------
# Algorithm unit tests (synthetic weights, no model download)
# ---------------------------------------------------------------------------

class TestQuantizeWeight:

    def _make_weight(self, rows=64, cols=256, seed=0):
        torch.manual_seed(seed)
        return torch.randn(rows, cols)

    def test_gptq_weight_shape_preserved(self):
        w = self._make_weight()
        cfg = QuantConfig(bits=4, group_size=32, sym=True)
        qw, scale, zp = _quantize_weight(w, cfg)
        assert qw.shape == w.shape
        assert scale.shape[0] == math.ceil(w.shape[1] / 32)

    def test_gptq_values_in_range_sym(self):
        w = self._make_weight()
        cfg = QuantConfig(bits=4, group_size=32, sym=True)
        qw, _, _ = _quantize_weight(w, cfg)
        assert qw.min() >= -(2 ** 3) - 1
        assert qw.max() <= (2 ** 3) - 1

    def test_gptq_small_group_size(self):
        w = self._make_weight(rows=16, cols=32)
        cfg = QuantConfig(bits=4, group_size=8, sym=False)
        qw, scale, zp = _quantize_weight(w, cfg)
        assert scale.shape[0] == 4

    def test_gptq_single_group_overshoot(self):
        """group_size > cols should still work."""
        w = self._make_weight(rows=8, cols=4)
        cfg = QuantConfig(bits=4, group_size=128, sym=True)
        qw, scale, _ = _quantize_weight(w, cfg)
        assert qw.shape == w.shape
        assert scale.numel() == 1

    def test_reconstruction_better_than_random(self):
        """Quantization should preserve signal better than random noise."""
        w = self._make_weight(rows=32, cols=128, seed=42)
        cfg = QuantConfig(bits=4, group_size=32, sym=True)
        qw, scale, _ = _quantize_weight(w, cfg)
        # Reconstruct
        rows, cols = w.shape
        gs = 32
        rec = torch.zeros_like(w)
        for g in range(math.ceil(cols / gs)):
            start = g * gs
            end = min(start + gs, cols)
            rec[:, start:end] = (qw[:, start:end] * scale[start:end])
        rel_err = (rec.float() - w.float()).norm() / (w.float().norm() + 1e-8)
        # Should be < 50% relative error for random weights at 4-bit
        assert rel_err < 0.5, f"Relative reconstruction error too high: {rel_err:.2%}"

    def test_deterministic_given_seed(self):
        """Same seed → same result."""
        w = self._make_weight()
        cfg = QuantConfig(bits=4, group_size=32, sym=True)
        torch.manual_seed(0)
        qw1, _, _ = _quantize_weight(w.clone(), cfg)
        torch.manual_seed(0)
        qw2, _, _ = _quantize_weight(w.clone(), cfg)
        assert torch.equal(qw1, qw2)


class TestReplaceLinearGPTQ:

    def _make_model(self, in_dim=8, out_dim=8, layers=3):
        m = torch.nn.Sequential(
            *[torch.nn.Linear(in_dim, out_dim, bias=True) for _ in range(layers)]
        )
        return m

    def test_replace_linear_changes_weights(self):
        model = self._make_model()
        original = [p.clone() for p in model.parameters()]
        cfg = QuantConfig(bits=4, group_size=8, sym=True)
        _replace_linear_with_quantized(model, cfg)
        # Weights should have changed
        changed = any(
            not torch.equal(o, p.data)
            for o, p in zip(original, model.parameters())
        )
        assert changed

    def test_replace_linear_preserves_buffers(self):
        model = self._make_model()
        cfg = QuantConfig(bits=4, group_size=8, sym=True)
        _replace_linear_with_quantized(model, cfg)
        # Each Linear should have _qtk_scale, _qtk_zero_point, _qtk_has_bias
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                assert hasattr(module, "_qtk_scale")
                assert hasattr(module, "_qtk_zero_point")
                assert hasattr(module, "_qtk_has_bias")


# ---------------------------------------------------------------------------
# Algorithm self-consistency (same method yields similar quality)
# ---------------------------------------------------------------------------

class TestRTNConsistency:

    def test_rtn_quantize_symmetric_good_recon(self):
        """RTN with symmetric quantization on random weights."""
        w = torch.randn(32, 128)
        cfg = QuantConfig(method=QuantMethod.RTN, bits=4, group_size=32, sym=True)
        from quant_toolkit.algorithms.rtn import _rtn_quantize_weight
        qw, scale, _ = _rtn_quantize_weight(w, bits=4, group_size=32, sym=True)
        rows, cols = w.shape
        gs = 32
        rec = torch.zeros_like(w)
        for g in range(math.ceil(cols / gs)):
            start = g * gs
            end = min(start + gs, cols)
            rec[:, start:end] = qw[:, start:end] * scale[start:end]
        rel = (rec.float() - w.float()).norm() / (w.float().norm() + 1e-8)
        assert rel < 0.7  # loose bound for RTN on random weights


# ---------------------------------------------------------------------------
# Integration-level smoke tests (slow, need model download)
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestHFSmoke:
    """Require a small HF model download. Skip with: -m "not slow"."""

    MODEL = "HuggingFaceH4/zephyr-7b-beta"  # small, open-weights; replace with smaller if needed

    # Fallback to a tiny model if zephyr is unavailable
    MODEL_FALLBACK = "hf-internal-testing/tiny-random-LlamaForCausalLM"

    @pytest.fixture()
    def tiny_model(self):
        from quant_toolkit.hf.integration import load_hf_model
        try:
            model, tok = load_hf_model(self.MODEL_FALLBACK, device_map="cpu")
        except Exception:
            pytest.skip("Could not load tiny model from HF")
        return model, tok

    def test_load_tiny_model(self, tiny_model):
        model, tok = tiny_model
        assert model is not None
        assert tok is not None

    def test_rtn_round_trip(self, tiny_model, tmp_path):
        model, _ = tiny_model
        cfg = QuantConfig(method=QuantMethod.RTN, bits=4, group_size=32, sym=False, output_dir=str(tmp_path))
        from quant_toolkit.algorithms.rtn import rtn_quantize_model
        qm = rtn_quantize_model(model, cfg)
        # Should still be runnable (no crash on a forward pass)
        dummy = torch.randint(0, 100, (1, 4))
        with torch.no_grad():
            _ = qm(dummy)


# ---------------------------------------------------------------------------
# CLI tests (no torch needed)
# ---------------------------------------------------------------------------

class TestCLI:

    def test_detect_command(self, capsys):
        from quant_toolkit.cli import _cmd_detect
        import argparse
        ns = argparse.Namespace(verbose=False)
        rc = _cmd_detect(ns)
        captured = capsys.readouterr()
        assert rc == 0
        assert "Backend:" in captured.out

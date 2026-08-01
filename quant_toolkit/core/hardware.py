"""Hardware detection and backend management."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from typing import Optional

from quant_toolkit.core.types import Backend


def detect_backend() -> Backend:
    """Detect the best available hardware backend.

    Checks in priority order:
    1. NVIDIA CUDA (via torch or nvidia-smi)
    2. AMD ROCm (via rocm-smi or torch)
    3. Huawei Ascend (via npu-smi or CANN)
    4. Intel XPU (via torch or oneAPI)
    5. Apple Silicon (M-series CPU — Metal / MPS)
    6. x86 CPU (Intel or AMD)

    Returns
    -------
    Backend
        The detected backend enum value.
    """
    # --- NVIDIA CUDA --------------------------------------------------------
    if _check_cuda():
        return Backend.CUDA

    # --- AMD ROCm -----------------------------------------------------------
    if _check_rocm():
        return Backend.ROCM

    # --- Huawei Ascend ------------------------------------------------------
    if _check_ascend():
        return Backend.ASCEND

    # --- Intel XPU ----------------------------------------------------------
    if _check_xpu():
        return Backend.XPU

    # --- Apple Silicon -------------------------------------------------------
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return Backend.CPU_APPLE

    # --- x86 CPU -------------------------------------------------------------
    machine = platform.machine().lower()
    if "amd" in machine or "x86_64" in machine or "x64" in machine:
        # Heuristic: AMD if the *brand* info hints at it; we can't reliably tell
        # without cpuid, so we default to CPU_INTEL for x86 and expose an override.
        return Backend.CPU_INTEL

    return Backend.CPU


# ---- private detection helpers --------------------------------------------


def _check_cuda() -> bool:
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode == 0 and result.stdout.strip():
            return True
    except FileNotFoundError:
        pass
    except subprocess.TimeoutExpired:
        pass
    # fallback: try torch
    try:
        import torch  # noqa: F401
        return torch.cuda.is_available()
    except ImportError:
        pass
    return False


def _check_rocm() -> bool:
    try:
        result = subprocess.run(
            ["rocm-smi", "--showid"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode == 0:
            return True
    except FileNotFoundError:
        pass
    except subprocess.TimeoutExpired:
        pass
    # torch fallback: HIP_VISIBLE_DEVICES is another indicator
    if os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("ROCM_VISIBLE_DEVICES"):
        return True
    try:
        import torch  # noqa: F401
        return hasattr(torch.version, "hip") and torch.version.hip is not None
    except ImportError:
        pass
    return False


def _check_ascend() -> bool:
    try:
        result = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode == 0:
            return True
    except FileNotFoundError:
        pass
    except subprocess.TimeoutExpired:
        pass
    # CANN environment variable
    if os.environ.get("ASCEND_HOME") or os.environ.get("ASCEND_DEVICE_ID"):
        return True
    return False


def _check_xpu() -> bool:
    try:
        import torch  # noqa: F401
        return hasattr(torch, "xpu") and torch.xpu.is_available()  # type: ignore[attr-defined]
    except (ImportError, AttributeError):
        pass
    try:
        import intel_extension_for_pytorch  # noqa: F401
        return True
    except ImportError:
        pass
    return False


def require_backend(backend: Backend) -> None:
    """Raise ImportError or RuntimeError if *backend* is not available.

    Parameters
    ----------
    backend : Backend
        The backend that must be present.

    Raises
    ------
    ImportError
        If required Python packages are missing.
    RuntimeError
        If the runtime GPU/driver is not accessible.
    """
    if backend == Backend.CUDA and not _check_cuda():
        raise RuntimeError(
            "NVIDIA CUDA backend selected but no CUDA device detected. "
            "Install CUDA drivers and PyTorch with CUDA support: "
            "https://pytorch.org/get-started/locally/"
        )
    if backend == Backend.ROCM and not _check_rocm():
        raise RuntimeError(
            "AMD ROCm backend selected but no ROCm device detected. "
            "See https://rocm.docs.amd.com/ for setup instructions."
        )
    if backend == Backend.ASCEND and not _check_ascend():
        raise RuntimeError(
            "Huawei Ascend backend selected but no NPU device detected. "
            "Install CANN (https://www.hiascend.com/) and set ASCEND_HOME."
        )
    if backend == Backend.XPU and not _check_xpu():
        raise RuntimeError(
            "Intel XPU backend selected but no XPU device detected. "
            "Install PyTorch with XPU support or Intel Extension for PyTorch."
        )
    # CPU backends are always available


def backend_to_torch_device(backend: Backend) -> str:
    """Map a Backend to a PyTorch device string (``"cuda"``, ``"cpu"``, …)."""
    mapping = {
        Backend.CUDA: "cuda",
        Backend.ROCM: "cuda",  # PyTorch HIP uses 'cuda' device string
        Backend.ASCEND: "npu",
        Backend.XPU: "xpu",
        Backend.CPU_INTEL: "cpu",
        Backend.CPU_AMD: "cpu",
        Backend.CPU_APPLE: "cpu",
        Backend.CPU: "cpu",
    }
    return mapping[backend]


def get_backend_capabilities(backend: Backend) -> dict:
    """Return a dict describing what the backend supports."""
    caps: dict = {
        "gptq": False,
        "awq": False,
        "int8": True,
        "fp8": False,
        "smoothquant": True,
        "rtn": True,
    }
    if backend in (Backend.CUDA, Backend.ROCM):
        caps.update({"gptq": True, "awq": True, "fp8": True})
    elif backend == Backend.ASCEND:
        caps.update({"fp8": True, "awq": True})
    elif backend == Backend.XPU:
        caps.update({"gptq": True, "awq": True, "fp8": True})
    elif backend in (Backend.CPU_INTEL, Backend.CPU_AMD, Backend.CPU_APPLE, Backend.CPU):
        # CPU backends can do AWQ/GPTQ via CPU kernels but slower
        caps.update({"gptq": True, "awq": True})
    return caps

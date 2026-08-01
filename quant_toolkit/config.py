"""Configuration helpers."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class QuantToolkitConfig:
    """Global configuration loaded from env vars or constructor."""

    cache_dir: str = field(default_factory=lambda: os.environ.get("QTK_CACHE_DIR", "./.qtk_cache"))
    log_level: str = field(default_factory=lambda: os.environ.get("QTK_LOG_LEVEL", "INFO"))
    default_device: str = field(default_factory=lambda: os.environ.get("QTK_DEVICE", "auto"))
    default_backend: Optional[str] = field(default_factory=lambda: os.environ.get("QTK_BACKEND"))
    hf_token: Optional[str] = field(default_factory=lambda: os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    quantized_model_dir: str = field(default_factory=lambda: os.environ.get("QTK_MODEL_DIR", "./quantized_models"))

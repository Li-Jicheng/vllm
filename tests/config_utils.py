# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline factories for real `ModelConfig` and `VllmConfig` test fixtures."""

from __future__ import annotations

import atexit
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from transformers import LlamaConfig, PretrainedConfig

from vllm.config import ModelConfig, VllmConfig

_CONFIG_DIRS: dict[str, str] = {}


def _get_local_config_dir(hf_config: PretrainedConfig) -> str:
    fingerprint = hashlib.sha256(
        json.dumps(hf_config.to_dict(), sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    config_dir = _CONFIG_DIRS.get(fingerprint)
    if config_dir is not None:
        return config_dir

    root = Path(tempfile.mkdtemp(prefix=f"vllm-test-config-{fingerprint}-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    config_dir = root / "config"
    config_dir.mkdir()
    hf_config.save_pretrained(config_dir)
    _CONFIG_DIRS[fingerprint] = str(config_dir)
    return str(config_dir)


def create_test_model_config(
    *, hf_config: PretrainedConfig | None = None, **kwargs: Any
) -> ModelConfig:
    """Create a real `ModelConfig` without network or checkpoint access.

    Constructs a `ModelConfig` from a minimal local `LlamaConfig` directory
    cached per process and keyed by the HF config contents, so its normal
    initialization, validation and defaults are exercised offline.

    Args:
        hf_config: Hugging Face config to materialize locally. Defaults to a
            minimal `LlamaConfig` with the `LlamaForCausalLM` architecture.
        **kwargs: Forwarded to `ModelConfig`. `skip_tokenizer_init` defaults
            to True because no tokenizer files are created.

    Returns:
        A real `ModelConfig` initialized from the cached local config.

    """
    if hf_config is None:
        hf_config = LlamaConfig(architectures=["LlamaForCausalLM"])
    kwargs.setdefault("skip_tokenizer_init", True)
    return ModelConfig(model=_get_local_config_dir(hf_config), **kwargs)


def create_test_vllm_config(
    *, model_config: ModelConfig | None = None, **kwargs: Any
) -> VllmConfig:
    """Create a real `VllmConfig` with a real offline `ModelConfig`.

    Args:
        model_config: `ModelConfig` to attach. Defaults to
            `create_test_model_config()`.
        **kwargs: Forwarded to `VllmConfig`.

    Returns:
        A real `VllmConfig` initialized through its normal constructor.

    """
    if model_config is None:
        model_config = create_test_model_config()
    return VllmConfig(model_config=model_config, **kwargs)

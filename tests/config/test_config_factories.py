# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the offline config factories in `tests/config_utils.py`."""

import socket
from pathlib import Path

import huggingface_hub.constants as hf_constants
import pytest
import torch
from transformers import LlamaConfig

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.config import ModelConfig, VllmConfig


@pytest.fixture
def offline_hf(monkeypatch, tmp_path):
    """Point the HF cache at an empty directory and fail on any socket use."""
    hf_home = tmp_path / "empty_hf_home"
    hf_home.mkdir()
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_home / "hub"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(hf_home / "hub"))
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)

    def blocked_connect(self, address):
        raise AssertionError(f"unexpected network connection to {address}")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    return hf_home


def test_create_test_model_config_offline(offline_hf):
    model_config = create_test_model_config(dtype=torch.bfloat16)

    assert isinstance(model_config, ModelConfig)
    assert model_config.dtype == torch.bfloat16
    assert model_config.skip_tokenizer_init is True
    assert model_config.hf_config.model_type == "llama"
    assert model_config.hf_text_config is model_config.hf_config
    assert model_config.architectures == ["LlamaForCausalLM"]
    assert model_config.quantization_config is None
    assert Path(model_config.model).is_dir()


def test_create_test_vllm_config_offline(offline_hf):
    vllm_config = create_test_vllm_config()

    assert isinstance(vllm_config, VllmConfig)
    assert isinstance(vllm_config.model_config, ModelConfig)
    assert vllm_config.model_config.hf_config.model_type == "llama"
    assert vllm_config.quant_config is None


def test_reuses_cached_config_dir(offline_hf):
    first = create_test_model_config(dtype=torch.bfloat16)
    second = create_test_model_config(dtype=torch.float16)

    assert first.model == second.model
    assert Path(first.model).is_dir()


def test_custom_hf_config_and_overrides(offline_hf):
    custom = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=128,
        architectures=["LlamaForCausalLM"],
    )
    model_config = create_test_model_config(
        hf_config=custom, hf_overrides={"max_position_embeddings": 4096}
    )
    default = create_test_model_config()

    assert model_config.model != default.model
    assert model_config.hf_config.hidden_size == 64
    assert model_config.hf_config.max_position_embeddings == 4096
    assert model_config.max_model_len == 4096

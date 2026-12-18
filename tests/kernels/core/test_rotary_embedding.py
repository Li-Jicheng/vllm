# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for miscellaneous utilities."""

import pytest
import torch

from tests.kernels.utils import opcheck
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding


def rotary_embedding_opcheck(
    rot,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None = None,
):
    cos_sin_cache = rot.cos_sin_cache.to(query.device, dtype=query.dtype)

    # ops.rotary_embedding() is a in-place operation
    # that updates the query and key tensors.
    opcheck(
        torch.ops._C.rotary_embedding,
        (positions, query, key, rot.head_size, cos_sin_cache, rot.is_neox_style),
    )


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("max_position", [11, 4096, 32768])
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("rotary_dim", [32])
@pytest.mark.parametrize("head_size", [32, 108])
@pytest.mark.parametrize("seq_len", [11, 1024])
@pytest.mark.parametrize("use_key", [True, False])
@pytest.mark.parametrize("head_stride_is_contiguous", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rotary_embedding_opcheck(
    default_vllm_config,
    dist_init,
    device,
    max_position,
    is_neox_style,
    rotary_dim,
    head_size,
    seq_len,
    use_key,
    head_stride_is_contiguous,
    dtype,
):
    batch_size = 1
    base = 10000
    num_heads = 7
    rot = RotaryEmbedding(
        head_size, rotary_dim, max_position, base, is_neox_style, dtype
    )

    positions = torch.randint(0, max_position, (batch_size, seq_len), device=device)
    head_stride = head_size + (64 if head_stride_is_contiguous else 0)

    query = torch.randn(
        batch_size, seq_len, num_heads, head_stride, dtype=dtype, device=device
    )
    key = torch.randn_like(query) if use_key else None
    query = query[..., :head_size]
    key = key[..., :head_size] if key is not None else None

    rotary_embedding_opcheck(rot, positions, query, key)

    # if we have a contiguous head stride, test the alternate
    # [..., num_heads * head_dim] shape/layout
    if head_stride_is_contiguous:
        rotary_embedding_opcheck(
            rot,
            positions,
            query.flatten(start_dim=-2),
            key.flatten(start_dim=-2) if key is not None else None,
        )


@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_rotary_embedding_non_collapsible_batch_stride(
    default_vllm_config,
    dist_init,
    is_neox_style,
    dtype,
):
    # [B, S, H, D] backed by [S, B, H, D] has stride(0) != S * stride(1).
    device = "cuda"
    head_size = 64
    num_q_heads, num_kv_heads = 4, 2
    batch_size, seq_len = 2, 3
    rot = RotaryEmbedding(head_size, head_size, 4096, 10000, is_neox_style, dtype)

    positions = torch.arange(
        batch_size * seq_len, device=device, dtype=torch.int64
    ).reshape(batch_size, seq_len)
    query = torch.randn(
        seq_len, batch_size, num_q_heads, head_size, device=device, dtype=dtype
    ).transpose(0, 1)
    key = torch.randn(
        seq_len, batch_size, num_kv_heads, head_size, device=device, dtype=dtype
    ).transpose(0, 1)
    ref_query, ref_key = rot.forward_native(
        positions, query.contiguous(), key.contiguous()
    )

    cos_sin_cache = rot.cos_sin_cache.to(device=device, dtype=dtype)
    torch.ops._C.rotary_embedding(
        positions, query, key, head_size, cos_sin_cache, is_neox_style
    )

    atol, rtol = (3e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    torch.testing.assert_close(query, ref_query, atol=atol, rtol=rtol)
    torch.testing.assert_close(key, ref_key, atol=atol, rtol=rtol)

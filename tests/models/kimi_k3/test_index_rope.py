# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Kimi K3 indexer RoPE Triton kernel."""

import os

import pytest
import torch

from vllm.models.kimi_k3.nvidia.index_rope import index_rope
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() and os.environ.get("TRITON_INTERPRET") != "1",
    reason="index_rope Triton kernel needs CUDA (or TRITON_INTERPRET=1 on CPU)",
)

T, H, D, ROPE_DIM, MAX_POS = 8, 4, 64, 32, 16


def _reference(index_q, index_k, positions, cache, rope_dim, interleave):
    q = index_q.clone()
    k = index_k.clone()
    half = rope_dim // 2
    dims = torch.arange(half)
    p1, p2 = (2 * dims, 2 * dims + 1) if interleave else (dims, dims + half)
    for t, pos in enumerate(positions.tolist()):
        cos = cache[pos, :half].float()
        sin = cache[pos, half : 2 * half].float()
        x1, x2 = q[t, :, p1].float(), q[t, :, p2].float()
        y1, y2 = k[t, p1].float(), k[t, p2].float()
        q[t, :, p1] = x1 * cos - x2 * sin
        q[t, :, p2] = x2 * cos + x1 * sin
        k[t, p1] = y1 * cos - y2 * sin
        k[t, p2] = y2 * cos + y1 * sin
    return q, k


def _make_inputs(device):
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(T, H, D, generator=gen).to(device)
    k = torch.randn(T, D, generator=gen).to(device)
    cache = (torch.randn(MAX_POS, ROPE_DIM, generator=gen) * 0.3).to(device)
    return q, k, cache


@pytest.mark.parametrize("interleave", [False, True])
def test_index_rope_in_range(interleave):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q, k, cache = _make_inputs(device)
    positions = torch.tensor(
        [0, 1, 2, 3, MAX_POS - 1, 7, 4, 5], dtype=torch.int64, device=device
    )
    expected_q, expected_k = _reference(q, k, positions, cache, ROPE_DIM, interleave)

    index_rope(q, k, positions, cache, ROPE_DIM, interleave)

    torch.testing.assert_close(q, expected_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k, expected_k, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("interleave", [False, True])
def test_index_rope_out_of_range_positions_are_clamped(interleave):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q, k, cache = _make_inputs(device)
    positions = torch.tensor(
        [-1, MAX_POS, MAX_POS + 100, 10**9, -12345, 0, MAX_POS - 1, 5],
        dtype=torch.int64,
        device=device,
    )
    clamped = torch.tensor(
        [0, MAX_POS - 1, MAX_POS - 1, MAX_POS - 1, 0, 0, MAX_POS - 1, 5],
        dtype=torch.int64,
        device=device,
    )
    expected_q, expected_k = _reference(q, k, clamped, cache, ROPE_DIM, interleave)

    index_rope(q, k, positions, cache, ROPE_DIM, interleave)

    torch.testing.assert_close(q, expected_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k, expected_k, rtol=1e-5, atol=1e-5)

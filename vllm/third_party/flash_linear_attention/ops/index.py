# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
import torch

from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.triton_utils import triton

from .utils import tensor_cache


@tensor_cache
def prepare_lens(cu_seqlens: torch.Tensor) -> torch.Tensor:
    return cu_seqlens[1:] - cu_seqlens[:-1]


@tensor_cache
def prepare_chunk_indices(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError(
            "cu_seqlens must be a 1-D tensor with at least 2 entries, "
            f"got shape {tuple(cu_seqlens.shape)}"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    # This will be fixed by https://github.com/vllm-project/vllm/pull/51540.
    with gpu_sync_allowed():
        seqlens = cu_seqlens.tolist()
        if seqlens[0] != 0:
            raise ValueError(f"cu_seqlens must start at 0, got {seqlens[0]}")
        lens = [b - a for a, b in zip(seqlens, seqlens[1:])]
        if any(n < 0 for n in lens):
            raise ValueError("cu_seqlens must be non-decreasing")
        chunk_counts = [triton.cdiv(n, chunk_size) for n in lens]
    indices = torch.cat([torch.arange(n) for n in chunk_counts])
    chunk_indices = torch.stack([indices.eq(0).cumsum(0) - 1, indices], 1)
    return async_tensor_h2d(
        chunk_indices, device=cu_seqlens.device, dtype=cu_seqlens.dtype
    )


@tensor_cache
def prepare_chunk_offsets(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    return torch.cat(
        [cu_seqlens.new_zeros(1), triton.cdiv(prepare_lens(cu_seqlens), chunk_size)]
    ).cumsum(-1)

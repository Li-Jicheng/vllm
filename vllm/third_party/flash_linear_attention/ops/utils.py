# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
import contextlib
import functools
import logging
import os
from collections.abc import Callable
from enum import Enum
from typing import Any, Literal

import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.platform_utils import cuda_get_device_properties

logger = logging.getLogger(__name__)

COMPILER_MODE = os.getenv("FLA_COMPILER_MODE") == "1"
FLA_CI_ENV = os.getenv("FLA_CI_ENV") == "1"

SUPPRESS_LEVEL = int(os.getenv("GDN_RECOMPUTE_SUPPRESS_LEVEL", "0"))

# Default chunk size used across FLA triton kernels (kda, chunk, chunk_o, etc.)
FLA_CHUNK_SIZE = 64


def tensor_cache(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator that caches the most recent results of a function with tensor inputs.

    This decorator will store the output of the decorated function for the most recent set of input tensors.
    The cache is limited to a fixed size (default is 4). When the cache is full, the oldest entry will be removed.

    Args:
        fn (Callable[..., torch.Tensor]):
            The function to be decorated. It should take tensor inputs and return tensor outputs.

    Returns:
        Callable[..., torch.Tensor]:
            A wrapped version of the input function with single-entry caching.
    """

    cache_entries: tuple[tuple | None, dict | None, Any] = []
    cache_size = 8

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cache_entries, cache_size
        for i, entry in enumerate(cache_entries):
            last_args, last_kwargs, last_result = entry
            if (
                len(args) == len(last_args)
                and len(kwargs) == len(last_kwargs)
                and all(a is b for a, b in zip(args, last_args))
                and all(
                    k in last_kwargs and v is last_kwargs[k] for k, v in kwargs.items()
                )
            ):
                cache_entries = (
                    cache_entries[:i]
                    + cache_entries[i + 1 :]
                    + [(args, kwargs, last_result)]
                )
                return last_result

        result = fn(*args, **kwargs)

        if len(cache_entries) >= cache_size:
            cache_entries = cache_entries[1:]
        cache_entries.append((args, kwargs, result))
        return result

    return wrapper


def input_guard(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        contiguous_args = (
            i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args
        )
        contiguous_kwargs = {
            k: (v if not isinstance(v, torch.Tensor) else v.contiguous())
            for k, v in kwargs.items()
        }

        tensor = None
        for arg in args:
            if isinstance(arg, torch.Tensor):
                tensor = arg
                break
        if tensor is None:
            for value in kwargs.values():
                if isinstance(value, torch.Tensor):
                    tensor = value
                    break

        if tensor is not None:
            ctx = torch.accelerator.device_index(tensor.device.index)
        else:
            ctx = contextlib.nullcontext()

        with ctx:
            return fn(*contiguous_args, **contiguous_kwargs)

    return wrapper


def make_contiguous(*tensors: torch.Tensor | None) -> tuple:
    """Materialize non-contiguous operands before a flat-offset kernel launch."""
    return tuple(
        t.contiguous() if isinstance(t, torch.Tensor) else t for t in tensors
    )


def validate_varlen_metadata(
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    *,
    batch_size: int,
    chunk_size: int,
) -> None:
    """Validate host-visible varlen launch metadata before a flat-offset launch.

    The kernels address every operand with flat offsets, so a strided or
    shape-inconsistent ``cu_seqlens`` / ``chunk_indices`` must be rejected
    before the launch. Only host-side metadata (shapes, dtypes, lengths) is
    checked here; the values of ``cu_seqlens`` are checked in
    ``prepare_chunk_indices`` where the host read already happens.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if cu_seqlens is not None:
        if batch_size != 1:
            raise ValueError(
                "Only batch size 1 is supported when cu_seqlens are provided, "
                f"got batch size {batch_size}"
            )
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError(
                "cu_seqlens must be a 1-D tensor with at least 2 entries, "
                f"got shape {tuple(cu_seqlens.shape)}"
            )
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"cu_seqlens must be int32 or int64, got {cu_seqlens.dtype}"
            )
    if chunk_indices is not None:
        if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2:
            raise ValueError(
                "chunk_indices must have shape (num_chunks, 2), "
                f"got {tuple(chunk_indices.shape)}"
            )
        if chunk_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"chunk_indices must be int32 or int64, got {chunk_indices.dtype}"
            )
        if cu_seqlens is not None:
            from .index import prepare_chunk_indices

            expected = len(prepare_chunk_indices(cu_seqlens, chunk_size))
            if chunk_indices.shape[0] != expected:
                raise ValueError(
                    f"chunk_indices has {chunk_indices.shape[0]} rows but "
                    f"cu_seqlens derives {expected} chunks"
                )


@functools.cache
def get_available_device() -> str:
    try:
        return triton.runtime.driver.active.get_current_target().backend
    except (RuntimeError, AttributeError):
        return "cpu"


@functools.cache
def _check_platform() -> Literal["nvidia", "amd", "intel", "musa"]:
    # Use vLLM's NVML-based platform: querying Triton here initializes CUDA at
    # import time, which forces the engine process to be spawned instead of forked.
    if current_platform.is_cuda():
        return "nvidia"
    if current_platform.is_rocm():
        return "amd"
    device = get_available_device()
    mapping = {
        "cuda": "nvidia",
        "hip": "amd",
        "xpu": "intel",
    }
    # return the mapped value, or the original if not found
    return mapping.get(device, device)


# For AMD GPUs, the triton backend is 'hip', while for Nvidia GPUs, the triton backend is 'cuda'.
# However, the torch backend is 'cuda' for both Nvidia and AMD GPUs.
# Therefore, we need to check the triton backend to determine the actual GPU vendor.
device = "cuda" if current_platform.is_cuda_alike() else get_available_device()
device_torch_lib = getattr(torch, device, None)
device_platform = _check_platform()

is_amd = device_platform == "amd"
is_intel = device_platform == "intel"
is_nvidia = device_platform == "nvidia"
is_intel_alchemist = is_intel and "Intel(R) Arc(TM) A" in torch.xpu.get_device_name(0)
is_nvidia_hopper = is_nvidia and (
    "NVIDIA H" in current_platform.get_device_name(0)
    or current_platform.get_device_capability(0).major >= 9
)
is_cdna3 = False
if is_amd:
    from vllm.platforms.rocm import get_cdna_version

    is_cdna3 = get_cdna_version() == 3
# The CDNA3 launchers pick configs by batch size.
use_cdna3_launchers = is_cdna3 and not envs.VLLM_BATCH_INVARIANT
use_cuda_graph = is_nvidia and os.environ.get("FLA_USE_CUDA_GRAPH", "0") == "1"
is_gather_supported = hasattr(triton.language, "gather")
is_tma_supported = (
    is_nvidia_hopper
    and os.getenv("FLA_USE_TMA", "0") == "1"
    and (
        hasattr(triton.language, "_experimental_make_tensor_descriptor")
        or hasattr(triton.language, "make_tensor_descriptor")
    )
)


def get_all_max_shared_mem():
    try:
        return [
            triton.runtime.driver.active.utils.get_device_properties(i)[
                "max_shared_mem"
            ]
            for i in range(device_torch_lib.device_count())
        ]
    except BaseException:
        return [-1]


class Backend(Enum):
    ADA = 101376  # RTX 4090
    AMPERE = 166912  # A100
    HOPPER = 232448  # H100
    DEFAULT = 102400  # Default

    @classmethod
    def get_shared_memory(cls, arch: str) -> int:
        try:
            return cls[arch.upper()].value
        except KeyError:
            return cls.DEFAULT.value


@functools.cache
def check_shared_mem(arch: str = "none", tensor_idx: int = 0) -> bool:
    try:
        if is_amd:
            # Triton's device query initializes HIP outside torch, so vLLM would
            # fork workers from an initialized parent and they could not use HIP.
            (max_shared_memory,) = cuda_get_device_properties(
                tensor_idx, ("shared_memory_per_block",)
            )
        else:
            max_shared_memory = get_all_max_shared_mem()[tensor_idx]
        return max_shared_memory >= Backend.get_shared_memory(arch)
    except Exception:
        return False

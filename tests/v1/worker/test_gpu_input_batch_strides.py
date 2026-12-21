# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strided 1-D inputs to the InputBatch sampling metadata kernels."""

import os

import pytest
import torch

pytest.importorskip("triton")

from vllm.platforms import current_platform  # noqa: E402
from vllm.v1.worker.gpu.input_batch import (  # noqa: E402
    expand_idx_mapping,
    get_num_sampled_and_rejected,
)


def _test_device():
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        return torch.device(current_platform.device_type)
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return None


_DEVICE = _test_device()
pytestmark = pytest.mark.skipif(
    _DEVICE is None,
    reason="requires CUDA, ROCm, XPU, or TRITON_INTERPRET=1",
)

SENTINEL = -99


def _strided_1d(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a stride-2 view of ``t`` plus its backing buffer.

    Odd backing positions hold ``SENTINEL`` so flat-pointer writes through
    the view are visible instead of silently aliasing neighboring elements.
    """
    step = 2
    backing = torch.full(
        (t.numel() * step + 1,), SENTINEL, dtype=t.dtype, device=t.device
    )
    view = backing[: t.numel() * step : step]
    view.copy_(t)
    assert torch.equal(view, t)
    assert not view.is_contiguous()
    return view, backing


def _expand_inputs():
    cu = torch.tensor([0, 3, 3, 7, 8, 13], dtype=torch.int32, device=_DEVICE)
    total = int(cu[-1])
    idx = torch.arange(total, dtype=torch.int64, device=_DEVICE) % 5
    return idx, total, cu


@pytest.mark.parametrize("strided_idx", [False, True])
@pytest.mark.parametrize("strided_cu", [False, True])
def test_expand_idx_mapping_reads_strided_1d_inputs(strided_idx, strided_cu):
    """expand_idx_mapping must honor stride-2 views of idx_mapping/cu_num_logits."""
    idx, total, cu = _expand_inputs()
    expected_idx, expected_pos = expand_idx_mapping(idx, total, cu, 4)

    idx_arg, idx_backing = _strided_1d(idx) if strided_idx else (idx, None)
    cu_arg, cu_backing = _strided_1d(cu) if strided_cu else (cu, None)

    got_idx, got_pos = expand_idx_mapping(idx_arg, total, cu_arg, 4)

    assert torch.equal(got_idx, expected_idx)
    assert torch.equal(got_pos, expected_pos)
    if idx_backing is not None:
        assert (idx_backing[1::2] == SENTINEL).all()
    if cu_backing is not None:
        assert (cu_backing[1::2] == SENTINEL).all()


def _sampled_inputs(single_token):
    seq_lens = torch.tensor([12, 4, 9, 3, 7], dtype=torch.int32, device=_DEVICE)
    prefill_len = torch.tensor([9, 4, 0, 6, 6], dtype=torch.int32, device=_DEVICE)
    idx_mapping = torch.tensor([4, 0, 3, 1, 2], dtype=torch.int64, device=_DEVICE)
    cu_num_logits = torch.tensor(
        [0, 4, 6, 9, 10, 15], dtype=torch.int32, device=_DEVICE
    )
    num_sampled = torch.tensor(
        [0, 0, 0, 0, 0] if single_token else [3, 1, 2, 2, 3],
        dtype=torch.int32,
        device=_DEVICE,
    )
    return num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len


@pytest.mark.parametrize("single_token", [False, True])
@pytest.mark.parametrize(
    "strided_field",
    ["num_sampled", "seq_lens", "cu_num_logits", "idx_mapping", "prefill_len", "all"],
)
def test_get_num_sampled_and_rejected_reads_strided_1d_inputs(
    single_token, strided_field
):
    """Every 1-D input, including the in-place num_sampled, must honor strides."""
    fields = ["num_sampled", "seq_lens", "cu_num_logits", "idx_mapping", "prefill_len"]

    base = _sampled_inputs(single_token)
    expected_sampled, expected_rejected = get_num_sampled_and_rejected(
        *(x.clone() for x in base), single_token=single_token
    )

    args = []
    backings = {}
    for name, value in zip(fields, base):
        value = value.clone()
        if strided_field in (name, "all"):
            view, backing = _strided_1d(value)
            args.append(view)
            backings[name] = backing
        else:
            args.append(value)

    got_sampled, got_rejected = get_num_sampled_and_rejected(
        *args, single_token=single_token
    )

    assert torch.equal(got_sampled, expected_sampled)
    assert torch.equal(got_rejected, expected_rejected)
    assert got_rejected.is_contiguous()
    for name, backing in backings.items():
        assert (backing[1::2] == SENTINEL).all(), name
    if "num_sampled" in backings:
        updated = backings["num_sampled"][::2][: got_sampled.numel()]
        assert torch.equal(updated, expected_sampled)

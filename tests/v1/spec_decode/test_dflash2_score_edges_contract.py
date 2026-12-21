# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch-contract checks for the DFlash2 score_edges Triton wrapper."""

import os

import pytest
import torch

from vllm.model_executor.models.qwen3_dflash2 import (
    _score_edges_reference,
    dflash2_score_edges_impl,
)
from vllm.platforms import current_platform

pytest.importorskip("triton")


def _test_device():
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        return torch.device(current_platform.device_type)
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return None


_DEVICE = _test_device()


def _inputs(device, dtype=torch.float32):
    generator = torch.Generator(device="cpu").manual_seed(0)
    vocab, rank, batch, steps, top_k = 17, 5, 2, 4, 3
    predecessors = torch.randn(vocab, rank, generator=generator).to(device, dtype)
    successors = torch.randn(vocab, rank, generator=generator).to(device, dtype)
    candidate_ids = torch.randint(
        vocab, (batch, steps, top_k), generator=generator
    ).to(device)
    unary = torch.randn(batch, steps, top_k, generator=generator).to(device, dtype)
    hidden = torch.randn(batch, steps, rank, generator=generator).to(device, dtype)
    anchors = torch.randint(vocab, (batch * 4,), generator=generator).to(device)[::4]
    return predecessors, successors, candidate_ids, unary, hidden, anchors, top_k


def _strided_table(t: torch.Tensor) -> torch.Tensor:
    """Same logical values as `t`, with a pad column after every stored column."""
    backing = torch.zeros(t.shape[0], t.shape[1] * 2, dtype=t.dtype, device=t.device)
    view = backing[:, ::2]
    view.copy_(t)
    assert torch.equal(view, t) and not view.is_contiguous()
    return view


def test_score_edges_rejects_mismatched_extents():
    pred, succ, cand, unary, hidden, anchors, top_k = _inputs(torch.device("cpu"))
    with pytest.raises(ValueError, match="successor_table"):
        dflash2_score_edges_impl(
            pred, succ[:, : succ.shape[1] // 2], cand, unary, hidden, anchors
        )
    with pytest.raises(ValueError, match="unary_logits"):
        dflash2_score_edges_impl(pred, succ, cand, unary[:, :1], hidden, anchors)
    with pytest.raises(ValueError, match="hidden"):
        dflash2_score_edges_impl(pred, succ, cand, unary, hidden[:, :1], anchors)


@pytest.mark.skipif(
    _DEVICE is None, reason="requires CUDA, ROCm, XPU, or TRITON_INTERPRET=1"
)
def test_fused_score_edges_matches_reference_with_strided_codebooks():
    pred, succ, cand, unary, hidden, anchors, top_k = _inputs(_DEVICE)
    expected = _score_edges_reference(
        pred, succ, cand, unary, hidden, anchors, top_k
    )
    actual = dflash2_score_edges_impl(
        _strided_table(pred),
        _strided_table(succ),
        cand,
        unary,
        hidden,
        anchors,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

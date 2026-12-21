# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds and stride handling in gather_draft_sampled."""

import os

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

_GATHER_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
requires_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"),
    reason="requires CUDA or TRITON_INTERPRET=1",
)


@requires_triton
def test_gather_draft_sampled_rejects_out_of_range_token_indices():
    """Out-of-range logits_indices (including negative values) must not read
    input_ids/positions out of bounds; the row becomes a -1 placeholder."""
    num_tokens = 8
    input_ids_backing = torch.cat(
        [
            torch.arange(100, 100 + num_tokens, dtype=torch.int32),
            torch.full((2,), 4242, dtype=torch.int32),
        ]
    ).to(_GATHER_DEVICE)
    positions_backing = torch.cat(
        [
            torch.arange(50, 50 + num_tokens, dtype=torch.int64),
            torch.full((2,), 999, dtype=torch.int64),
        ]
    ).to(_GATHER_DEVICE)
    input_ids = input_ids_backing[:num_tokens]
    positions = positions_backing[:num_tokens]
    logits_indices = torch.tensor(
        [0, 1, 2, num_tokens, num_tokens + 1, -1],
        dtype=torch.int64,
        device=_GATHER_DEVICE,
    )
    num_logits = logits_indices.shape[0]
    expanded_idx_mapping = torch.zeros(
        num_logits, dtype=torch.int64, device=_GATHER_DEVICE
    )
    expanded_local_pos = torch.zeros(
        num_logits, dtype=torch.int32, device=_GATHER_DEVICE
    )
    prefill_len = torch.full((1,), 100, dtype=torch.int32, device=_GATHER_DEVICE)

    draft_sampled, pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
    )
    assert draft_sampled.tolist() == [100, 101, 102, -1, -1, -1]
    assert pos.tolist() == [50, 51, 52, 0, 0, 0]


@requires_triton
def test_gather_draft_sampled_rejects_out_of_range_request_states():
    """Out-of-range expanded_idx_mapping values must not read prefill_len out
    of bounds or open the placeholder gate."""
    num_logits = 6
    input_ids = torch.arange(
        100, 100 + num_logits, dtype=torch.int32, device=_GATHER_DEVICE
    )
    positions = torch.arange(
        50, 50 + num_logits, dtype=torch.int64, device=_GATHER_DEVICE
    )
    logits_indices = torch.arange(num_logits, dtype=torch.int64, device=_GATHER_DEVICE)
    # Rows 1..5 are placeholders: local_pos=1 > 0 and
    # pos - local_pos = 50..54 < prefill_len=100.
    expanded_local_pos = torch.tensor(
        [0, 1, 1, 1, 1, 1], dtype=torch.int32, device=_GATHER_DEVICE
    )
    expanded_idx_mapping = torch.zeros(
        num_logits, dtype=torch.int64, device=_GATHER_DEVICE
    )
    expanded_idx_mapping[3] = 2  # max_num_reqs == 2
    expanded_idx_mapping[4] = -1
    # The out-of-bounds backing cell holds prefill_len=0, which would open the
    # placeholder gate if read.
    prefill_backing = torch.tensor(
        [100, 100, 0, 0], dtype=torch.int32, device=_GATHER_DEVICE
    )
    prefill_len = prefill_backing[:2]

    draft_sampled, pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
    )
    assert draft_sampled.tolist() == [100, -1, -1, -1, -1, -1]
    assert pos.tolist() == [50, 51, 52, 53, 54, 55]


@requires_triton
def test_gather_draft_sampled_strided_local_pos_matches_contiguous():
    """expanded_local_pos may be a strided view; the placeholder gate must see
    its logical values."""
    num_tokens = 8
    input_ids = torch.arange(
        100, 100 + num_tokens, dtype=torch.int32, device=_GATHER_DEVICE
    )
    positions = torch.arange(
        50, 50 + num_tokens, dtype=torch.int64, device=_GATHER_DEVICE
    )
    logits_indices = torch.arange(num_tokens, dtype=torch.int64, device=_GATHER_DEVICE)
    expanded_idx_mapping = torch.zeros(
        num_tokens, dtype=torch.int64, device=_GATHER_DEVICE
    )
    prefill_len = torch.full((1,), 100, dtype=torch.int32, device=_GATHER_DEVICE)
    local_pos = torch.arange(num_tokens, dtype=torch.int32, device=_GATHER_DEVICE)
    strided = torch.zeros(2 * num_tokens, dtype=torch.int32, device=_GATHER_DEVICE)[::2]
    strided.copy_(local_pos)
    assert strided.stride(0) == 2 and torch.equal(strided, local_pos)

    expected, expected_pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        local_pos,
        prefill_len,
    )
    actual, actual_pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        strided,
        prefill_len,
    )
    assert expected.tolist() == [100, -1, -1, -1, -1, -1, -1, -1]
    assert actual.tolist() == expected.tolist()
    assert torch.equal(actual_pos, expected_pos)


@requires_triton
def test_gather_draft_sampled_last_valid_request_state_with_num_drafts():
    """The last in-range request state still gathers and applies num_drafts."""
    num_logits = 4
    input_ids = torch.arange(
        100, 100 + num_logits, dtype=torch.int32, device=_GATHER_DEVICE
    )
    positions = torch.arange(
        50, 50 + num_logits, dtype=torch.int64, device=_GATHER_DEVICE
    )
    logits_indices = torch.tensor(
        [0, 1, 2, num_logits - 1], dtype=torch.int64, device=_GATHER_DEVICE
    )
    expanded_idx_mapping = torch.full(
        (num_logits,), 1, dtype=torch.int64, device=_GATHER_DEVICE
    )
    expanded_local_pos = torch.arange(
        num_logits, dtype=torch.int32, device=_GATHER_DEVICE
    )
    prefill_len = torch.tensor([1, 1], dtype=torch.int32, device=_GATHER_DEVICE)
    num_drafts = torch.tensor([0, 2], dtype=torch.int32, device=_GATHER_DEVICE)

    draft_sampled, pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        num_drafts,
    )
    assert draft_sampled.tolist() == [100, 101, 102, -1]
    assert pos.tolist() == [50, 51, 52, 53]

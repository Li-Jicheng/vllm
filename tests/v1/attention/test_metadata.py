# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

QUERY_START_LOC = [0, 2, 5, 8, 10]
NUM_TOKENS = 10
SENTINEL = 7777


@pytest.mark.cpu_test
def test_compute_token_to_req_indices_rejects_non_contiguous_out() -> None:
    """The kernel stores with flat offsets, so a strided `out` must be rejected
    instead of silently miswriting the view and its parent buffer."""
    query_start_loc = torch.tensor(QUERY_START_LOC, dtype=torch.int32)
    parent = torch.full((2 * NUM_TOKENS,), SENTINEL, dtype=torch.int32)
    out = parent[::2]
    assert out.stride(0) == 2

    with pytest.raises(AssertionError, match="out"):
        compute_token_to_req_indices(query_start_loc, out, NUM_TOKENS, NUM_TOKENS)

    assert (parent == SENTINEL).all()


@pytest.mark.cpu_test
def test_compute_token_to_req_indices_rejects_non_contiguous_query_start_loc() -> (
    None
):
    """The kernel loads `query_start_loc` with flat offsets, so a strided view
    must be rejected instead of mapping tokens to the wrong requests."""
    parent = torch.tensor(
        [0, SENTINEL, 2, SENTINEL, 5, SENTINEL, 8, SENTINEL, 10],
        dtype=torch.int32,
    )
    query_start_loc = parent[::2]
    out = torch.full((NUM_TOKENS,), SENTINEL, dtype=torch.int32)
    assert query_start_loc.stride(0) == 2

    with pytest.raises(AssertionError, match="query_start_loc"):
        compute_token_to_req_indices(query_start_loc, out, NUM_TOKENS, NUM_TOKENS)

    assert (out == SENTINEL).all()

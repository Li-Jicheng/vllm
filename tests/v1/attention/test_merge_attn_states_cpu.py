# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.attention.ops.merge_attn_states import _merge_attn_states_torch

DEVICE = torch.device("cpu")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "prefix_lse_value, suffix_lse_value",
    [
        (float("-inf"), float("-inf")),
        (float("inf"), float("-inf")),
    ],
)
def test_merge_attn_states_torch_double_empty(
    dtype: torch.dtype, prefix_lse_value: float, suffix_lse_value: float
) -> None:
    """Both partitions empty must emit zero output and -inf LSE regardless of
    the payload stored in the empty partitions."""
    num_tokens, num_heads, head_size = 2, 4, 16
    output = torch.empty((num_tokens, num_heads, head_size), dtype=dtype, device=DEVICE)
    output_lse = torch.empty((num_heads, num_tokens), device=DEVICE)
    prefix_output = torch.full_like(output, 3.5)
    suffix_output = torch.full_like(output, -1.5)
    prefix_lse = torch.full((num_heads, num_tokens), prefix_lse_value, device=DEVICE)
    suffix_lse = torch.full_like(prefix_lse, suffix_lse_value)

    _merge_attn_states_torch(
        output,
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        output_lse=output_lse,
    )

    assert torch.equal(output, torch.zeros_like(output))
    assert torch.isneginf(output_lse).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_merge_attn_states_torch_nan_lse_propagates(dtype: torch.dtype) -> None:
    """A NaN LSE paired with -inf must propagate NaN to both output and LSE."""
    num_tokens, num_heads, head_size = 2, 4, 16
    output = torch.empty((num_tokens, num_heads, head_size), dtype=dtype, device=DEVICE)
    output_lse = torch.empty((num_heads, num_tokens), device=DEVICE)
    prefix_output = torch.full_like(output, 3.5)
    suffix_output = torch.full_like(output, -1.5)
    prefix_lse = torch.full((num_heads, num_tokens), float("nan"), device=DEVICE)
    suffix_lse = torch.full((num_heads, num_tokens), float("-inf"), device=DEVICE)
    prefix_lse[:, 1] = float("-inf")
    suffix_lse[:, 1] = float("nan")

    _merge_attn_states_torch(
        output,
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        output_lse=output_lse,
    )

    assert torch.isnan(output).all()
    assert torch.isnan(output_lse).all()

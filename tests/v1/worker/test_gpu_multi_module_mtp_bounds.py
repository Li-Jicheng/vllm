# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds checks for multi-module MTP draft-input hidden states."""

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not current_platform.is_cuda_alike():
    pytest.skip(
        "CUDA required for multi-module MTP kernel tests", allow_module_level=True
    )

from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (  # noqa: E402
    prepare_input_hidden_states_and_embeddings,
)

DEVICE = current_platform.device_type
MAX_REQS = 4
MAX_TOKENS = 64
HIDDEN_SIZE = 16
STEPS = 4
CACHE_SLOTS = STEPS - 1
FRONT_ROWS = 12
TAIL_ROWS = 8
SENTINEL = 7.0
TARGET_TAIL = 9.0
POISON = 55.0
EMBED_SENTINEL = 13.0
EMBED_POISON = 66.0


def _make_buffers(qsl, idx_mapping, num_rejected, num_cached_tokens, use_embeds):
    num_reqs = len(idx_mapping)
    buffers = InputBuffers(MAX_REQS, MAX_TOKENS, DEVICE)
    batch = InputBatch.make_dummy(num_reqs, 8, buffers, max_query_len=8)
    batch.idx_mapping.copy_(
        torch.tensor(idx_mapping, dtype=torch.int64, device=DEVICE)
    )
    qsl_padded = qsl + [qsl[-1]] * (MAX_REQS + 1 - len(qsl))
    buffers.query_start_loc.copy_(
        torch.tensor(qsl_padded, dtype=torch.int32, device=DEVICE)
    )

    hidden_buf = torch.full(
        (MAX_TOKENS + TAIL_ROWS, HIDDEN_SIZE),
        SENTINEL,
        dtype=torch.float32,
        device=DEVICE,
    )
    hidden_buf[:MAX_TOKENS].zero_()
    target_buf = torch.full(
        (MAX_TOKENS + TAIL_ROWS, HIDDEN_SIZE),
        TARGET_TAIL,
        dtype=torch.float32,
        device=DEVICE,
    )
    target_buf[:MAX_TOKENS] = torch.arange(
        MAX_TOKENS * HIDDEN_SIZE, dtype=torch.float32, device=DEVICE
    ).view(MAX_TOKENS, HIDDEN_SIZE)

    cache_buf = torch.full(
        (FRONT_ROWS + MAX_REQS * CACHE_SLOTS + TAIL_ROWS, HIDDEN_SIZE),
        POISON,
        dtype=torch.float32,
        device=DEVICE,
    )
    cached = cache_buf[
        FRONT_ROWS : FRONT_ROWS + MAX_REQS * CACHE_SLOTS
    ].view(MAX_REQS, CACHE_SLOTS, HIDDEN_SIZE)
    for req in range(MAX_REQS):
        for slot in range(CACHE_SLOTS):
            cached[req, slot].fill_((req + 1) * 100 + slot + 1)

    nct_buf = torch.full((4 + MAX_REQS + 4,), 2, dtype=torch.int32, device=DEVICE)
    num_cached = nct_buf[4 : 4 + MAX_REQS]
    nct_vals = list(num_cached_tokens) + [0] * (MAX_REQS - num_reqs)
    num_cached.copy_(
        torch.tensor(nct_vals, dtype=torch.int32, device=DEVICE)
    )
    rejected = torch.tensor(num_rejected, dtype=torch.int32, device=DEVICE)

    embeds_buf = None
    cached_embeds_buf = None
    input_embeds = None
    cached_embeds = None
    if use_embeds:
        embeds_buf = torch.full(
            (MAX_TOKENS + TAIL_ROWS, HIDDEN_SIZE),
            EMBED_SENTINEL,
            dtype=torch.float32,
            device=DEVICE,
        )
        embeds_buf[:MAX_TOKENS].zero_()
        input_embeds = embeds_buf[:MAX_TOKENS]
        cached_embeds_buf = torch.full(
            (FRONT_ROWS + MAX_REQS * CACHE_SLOTS + TAIL_ROWS, HIDDEN_SIZE),
            EMBED_POISON,
            dtype=torch.float32,
            device=DEVICE,
        )
        cached_embeds = cached_embeds_buf[
            FRONT_ROWS : FRONT_ROWS + MAX_REQS * CACHE_SLOTS
        ].view(MAX_REQS, CACHE_SLOTS, HIDDEN_SIZE)
        for req in range(MAX_REQS):
            for slot in range(CACHE_SLOTS):
                cached_embeds[req, slot].fill_((req + 1) * 100 + slot + 1)

    max_query_len = max(qsl[i + 1] - qsl[i] for i in range(num_reqs))
    prepare_input_hidden_states_and_embeddings(
        num_reqs,
        max_query_len,
        hidden_buf[:MAX_TOKENS],
        target_buf[:MAX_TOKENS],
        cached,
        num_cached,
        input_embeds,
        cached_embeds,
        batch,
        buffers,
        rejected,
        STEPS,
    )
    return hidden_buf, target_buf[:MAX_TOKENS], cached, embeds_buf, cached_embeds


def test_valid_metadata_keeps_reprefill_window():
    hidden_buf, target, cached, _, _ = _make_buffers(
        [0, 4, 8], [0, 1], [2, 2], [2, 2], use_embeds=False
    )
    for req, start in ((0, 0), (1, 4)):
        torch.testing.assert_close(
            hidden_buf[start], cached[req, CACHE_SLOTS - 1], rtol=0, atol=0
        )
        torch.testing.assert_close(
            hidden_buf[start + 1 : start + 3], target[start : start + 2],
            rtol=0, atol=0,
        )
        assert not hidden_buf[start + 3].any()
    assert (hidden_buf[MAX_TOKENS:] == SENTINEL).all()


@pytest.mark.parametrize("use_embeds", [False, True])
def test_reprefill_loop_clamped_to_cache_window(use_embeds):
    hidden_buf, target, cached, embeds_buf, cached_embeds = _make_buffers(
        [0, 60, 64], [0, 1], [0, 100], [0, 5], use_embeds=use_embeds
    )
    torch.testing.assert_close(hidden_buf[:60], target[:60], rtol=0, atol=0)
    torch.testing.assert_close(
        hidden_buf[60:63], cached[1, :CACHE_SLOTS], rtol=0, atol=0
    )
    assert not hidden_buf[63].any()
    assert (hidden_buf[MAX_TOKENS:] == SENTINEL).all()
    if use_embeds:
        torch.testing.assert_close(
            embeds_buf[60:63], cached_embeds[1, :CACHE_SLOTS], rtol=0, atol=0
        )
        assert not embeds_buf[63].any()
        assert (embeds_buf[MAX_TOKENS:] == EMBED_SENTINEL).all()


def test_negative_num_rejected_does_not_widen_copy_window():
    hidden_buf, target, _, _, _ = _make_buffers(
        [0, 58, 62], [0, 1], [0, -6], [0, 2], use_embeds=False
    )
    torch.testing.assert_close(hidden_buf[:62], target[:62], rtol=0, atol=0)
    assert not hidden_buf[62:64].any()
    assert (hidden_buf[MAX_TOKENS:] == SENTINEL).all()


def test_negative_num_cached_tokens_does_not_shift_copy_window():
    hidden_buf, target, _, _, _ = _make_buffers(
        [0, 60, 64], [0, 1], [0, 0], [0, -2], use_embeds=False
    )
    torch.testing.assert_close(hidden_buf[:60], target[:60], rtol=0, atol=0)
    torch.testing.assert_close(hidden_buf[60:64], target[60:64], rtol=0, atol=0)
    assert (hidden_buf[MAX_TOKENS:] == SENTINEL).all()


def test_negative_idx_mapping_is_skipped():
    hidden_buf, target, _, _, _ = _make_buffers(
        [0, 4, 8], [0, -3], [0, 2], [0, 0], use_embeds=False
    )
    torch.testing.assert_close(hidden_buf[:4], target[:4], rtol=0, atol=0)
    assert not hidden_buf[4:8].any()
    assert (hidden_buf[MAX_TOKENS:] == SENTINEL).all()

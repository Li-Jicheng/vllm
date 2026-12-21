# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side bounds validation for the DASH paged attention ops."""

import pytest
import torch

from vllm.v1.attention.ops import dash_attention as dash_ops

H, D, B, T, NP = 2, 64, 16, 24, 4
SP = {
    "sparse_block_size": 16,
    "sparse_local_block": 1,
    "sparse_attention_freq": [1],
    "sparse_index_dim": 32,
}
ROLES = torch.tensor([2, 1] + [0] * 8 + [2, 1] + [0] * 12, dtype=torch.int64)


def _tokens():
    torch.manual_seed(0)
    k = torch.randn(T, H, D, dtype=torch.bfloat16) * 0.4
    v = torch.randn(T, H, D, dtype=torch.bfloat16) * 0.4
    ik = torch.randn(T, D, dtype=torch.bfloat16) * 0.4
    slots = torch.arange(T, dtype=torch.int64)
    return k, v, ik, slots


def _build_cache(**kwargs):
    k, v, ik, slots = _tokens()
    cache = torch.zeros(NP, H + 1, B, 2 * D, dtype=torch.bfloat16)
    dash_ops.cache_dash_prefill(
        k, v, ik, ROLES, slots, cache, SP, head_cls=kwargs.get("head_cls")
    )
    return cache


def _decode_args():
    torch.manual_seed(0)
    n = 2
    q = torch.randn(n, H, D, dtype=torch.bfloat16) * 0.4
    k = torch.randn(n, H, D, dtype=torch.bfloat16) * 0.4
    v = torch.randn(n, H, D, dtype=torch.bfloat16) * 0.4
    iq = torch.randn(n, D, dtype=torch.bfloat16) * 0.4
    ik = torch.randn(n, D, dtype=torch.bfloat16) * 0.4
    roles = torch.zeros(n, dtype=torch.int64)
    bt = torch.arange(NP, dtype=torch.int32).view(1, -1).repeat(n, 1)
    seq_lens = torch.tensor([T, T - 4], dtype=torch.int32)
    slots = torch.tensor([T - 1, T - 5], dtype=torch.int64)
    head_cls = torch.randn(D, dtype=torch.float32) * 0.1
    return q, k, v, iq, ik, roles, bt, seq_lens, slots, head_cls


def _call_decode(cache, q, k, v, iq, ik, roles, bt, seq_lens, slots, head_cls):
    return dash_ops.paged_dash_decode(
        q, k, v, iq, ik, roles, cache, bt, seq_lens, slots,
        head_cls, SP, 0, NP * B, backend="FLASH_ATTN",
    )


def test_cache_dash_prefill_rejects_out_of_range_slots():
    k, v, ik, slots = _tokens()
    for bad_slot in (-1, NP * B):
        bad = slots.clone()
        bad[0] = bad_slot
        cache = torch.zeros(NP, H + 1, B, 2 * D, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="slots must lie in"):
            dash_ops.cache_dash_prefill(k, v, ik, ROLES, bad, cache, SP)
        assert not cache.any()


def test_cache_dash_prefill_accepts_valid_slots():
    cache = _build_cache()
    assert cache.any()


def test_paged_dash_prefill_rejects_out_of_pool_block_table():
    cache = _build_cache()
    q = torch.zeros(T, H, D, dtype=torch.bfloat16)
    iq = torch.zeros(T, D, dtype=torch.bfloat16)
    ik = torch.zeros(T, D, dtype=torch.bfloat16)
    positions = torch.zeros(4, T, dtype=torch.int64)
    head_cls = torch.zeros(D)
    bt = torch.tensor([[NP, 1]], dtype=torch.int32)
    with pytest.raises(ValueError, match="block_table page ids must lie in"):
        dash_ops.paged_dash_prefill(
            q, q, q, iq, ik, ROLES, positions, cache, bt, T, torch.arange(T),
            head_cls, SP, 0, "FLASH_ATTN",
        )


def test_paged_dash_decode_rejects_out_of_pool_block_table():
    cache = _build_cache()
    args = list(_decode_args())
    args[6][0, 0] = NP
    with pytest.raises(ValueError, match="block_table page ids must lie in"):
        _call_decode(cache, *args)


def test_paged_dash_decode_rejects_seq_lens_past_written_cache():
    cache = _build_cache()
    args = list(_decode_args())
    args[7][0] = T + 8
    with pytest.raises(ValueError, match="exceeds the written cache tokens"):
        _call_decode(cache, *args)


def test_paged_dash_decode_rejects_slot_past_pool():
    cache = _build_cache()
    args = list(_decode_args())
    args[8][0] = NP * B
    with pytest.raises(ValueError, match="slots must lie below"):
        _call_decode(cache, *args)


class _RecordingLauncher:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


@pytest.fixture
def stub_kernels(monkeypatch):
    launchers = {}
    for name in ("_coordinates", "_write", "_scores", "_gather_segments"):
        launcher = _RecordingLauncher()
        launchers[name] = launcher
        monkeypatch.setattr(dash_ops, name, launcher)
    monkeypatch.setattr(
        dash_ops, "decode_page_rope", lambda x, tok, page, sp, main: x
    )
    monkeypatch.setattr(
        dash_ops, "route_blocks",
        lambda scores, candidate, sp, layer_idx: (
            torch.zeros(scores.shape[0], 1, dtype=torch.int64),
            torch.zeros(scores.shape[0], 1),
            torch.ones(scores.shape[0], 1, dtype=torch.bool),
        ),
    )
    monkeypatch.setattr(
        dash_ops, "flash_dash_attention",
        lambda q, k, v, used, bias, backend, bs, local: torch.zeros_like(q),
    )
    return launchers


def test_paged_dash_decode_dispatches_valid_control_inputs(stub_kernels):
    cache = _build_cache()
    args = list(_decode_args())
    out = _call_decode(cache, *args)
    assert out.shape == (2, H, D)
    for name in ("_coordinates", "_write", "_scores", "_gather_segments"):
        assert len(stub_kernels[name].launches) == 1


def test_paged_dash_decode_skips_host_checks_during_capture(monkeypatch):
    monkeypatch.setattr(dash_ops, "_is_stream_capturing", lambda: True)
    launcher = _RecordingLauncher()
    for name in ("_coordinates", "_write", "_scores", "_gather_segments"):
        monkeypatch.setattr(dash_ops, name, launcher)
    monkeypatch.setattr(
        dash_ops, "decode_page_rope", lambda x, tok, page, sp, main: x
    )
    monkeypatch.setattr(
        dash_ops, "route_blocks",
        lambda scores, candidate, sp, layer_idx: (
            torch.zeros(scores.shape[0], 1, dtype=torch.int64),
            torch.zeros(scores.shape[0], 1),
            torch.ones(scores.shape[0], 1, dtype=torch.bool),
        ),
    )
    monkeypatch.setattr(
        dash_ops, "flash_dash_attention",
        lambda q, k, v, used, bias, backend, bs, local: torch.zeros_like(q),
    )
    cache = _build_cache()
    args = list(_decode_args())
    args[6][0, 0] = NP
    _call_decode(cache, *args)
    assert launcher.launches

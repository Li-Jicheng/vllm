# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch-contract tests for the vendored FLA varlen kernels.

The Triton kernels address operands with flat offsets, so non-contiguous
operands must be materialized and inconsistent cu_seqlens / chunk_indices
metadata must be rejected before the launch.
"""

import pytest
import torch

from vllm.models.glm5next.amd.ops.third_party.kda import kernels as glm_amd
from vllm.models.glm5next.nvidia.ops.third_party.kda import kernels as glm_nvidia
from vllm.models.kimi_k3.amd.ops.third_party.kda import chunk as kimi_amd
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import chunk as kimi_nvidia
from vllm.third_party.flash_linear_attention.ops import (
    chunk_o,
    chunk_scaled_dot_kkt,
    cumsum,
    kda,
    wy_fast,
)


class _LauncherRecorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _stride_view(t: torch.Tensor) -> torch.Tensor:
    big = torch.zeros(*t.shape[:-1], t.shape[-1] * 2, dtype=t.dtype)
    return big[..., ::2]


def _base_kwargs(key: str):
    t = torch.randn
    return {
        "chunk_o": dict(
            q=t(1, 64, 2, 32),
            k=t(1, 64, 2, 32),
            v=t(1, 64, 4, 32),
            h=t(1, 1, 4, 32, 32),
            g=t(1, 64, 4),
            scale=0.5,
            chunk_size=64,
        ),
        "wy_fast": dict(
            k=t(1, 64, 2, 64),
            v=t(1, 64, 2, 64),
            beta=torch.rand(1, 64, 2),
            g_cumsum=t(1, 64, 2),
            A=t(1, 64, 2, 64),
            cu_seqlens=None,
            chunk_indices=None,
        ),
        "kkt": dict(
            k=t(1, 64, 2, 64),
            g=t(1, 64, 2),
            beta=torch.rand(1, 64, 2),
            chunk_size=64,
        ),
        "cumsum_scalar": dict(g=t(1, 64, 2), chunk_size=64),
        "cumsum_vector": dict(g=t(1, 64, 2, 32), chunk_size=64),
        "kda_wy": dict(
            k=t(1, 64, 2, 32),
            v=t(1, 64, 2, 32),
            beta=torch.rand(1, 64, 2),
            A=t(1, 64, 2, 64),
        ),
        "kda_o": dict(
            q=t(1, 64, 2, 32),
            v=t(1, 64, 2, 32),
            g=t(1, 64, 2, 32),
            A=t(1, 64, 2, 64),
            h=t(1, 1, 2, 32, 32),
            o=t(1, 64, 2, 32),
            scale=0.5,
            chunk_size=64,
        ),
        "kda_gate": dict(
            raw_g=t(1, 64, 2, 32),
            A_log=t(2),
            g_bias=t(2, 32),
            beta=1.0,
            threshold=20.0,
            chunk_size=64,
        ),
        "kimi_gate": dict(
            raw_g=t(1, 64, 2, 32),
            raw_beta=torch.rand(1, 64, 2),
            A_log=t(2),
            g_bias=t(2, 32),
            beta=1.0,
            threshold=20.0,
            chunk_size=64,
        ),
    }[key]


SPECS = [
    ("tp.chunk_fwd_o", chunk_o, "chunk_fwd_o", "chunk_fwd_kernel_o", "chunk_o"),
    ("tp.recompute_w_u_fwd", wy_fast, "recompute_w_u_fwd", "recompute_w_u_fwd_kernel", "wy_fast"),
    (
        "tp.chunk_scaled_dot_kkt_fwd",
        chunk_scaled_dot_kkt,
        "chunk_scaled_dot_kkt_fwd",
        "chunk_scaled_dot_kkt_fwd_kernel",
        "kkt",
    ),
    (
        "tp.chunk_local_cumsum_scalar",
        cumsum,
        "chunk_local_cumsum_scalar",
        "chunk_local_cumsum_scalar_kernel",
        "cumsum_scalar",
    ),
    (
        "tp.chunk_local_cumsum_vector",
        cumsum,
        "chunk_local_cumsum_vector",
        "chunk_local_cumsum_vector_kernel",
        "cumsum_vector",
    ),
    ("tp_kda.recompute_w_u_fwd", kda, "recompute_w_u_fwd", "recompute_w_u_fwd_kernel", "kda_wy"),
    (
        "tp_kda.chunk_gla_fwd_o_gk",
        kda,
        "chunk_gla_fwd_o_gk",
        "chunk_gla_fwd_kernel_o",
        "kda_o",
    ),
    (
        "tp_kda.fused_kda_gate_chunk_cumsum",
        kda,
        "fused_kda_gate_chunk_cumsum",
        "kda_gate_cumsum_fwd_kernel",
        "kda_gate",
    ),
]
for _label, _mod in (("kimi_n", kimi_nvidia), ("kimi_a", kimi_amd)):
    SPECS += [
        (
            _label + ".recompute_w_u_fwd",
            _mod,
            "recompute_w_u_fwd",
            "recompute_w_u_fwd_kernel",
            "kda_wy",
        ),
        (
            _label + ".chunk_gla_fwd_o_gk",
            _mod,
            "chunk_gla_fwd_o_gk",
            "chunk_gla_fwd_kernel_o",
            "kda_o",
        ),
        (
            _label + ".fused_kda_gate_chunk_cumsum",
            _mod,
            "fused_kda_gate_chunk_cumsum",
            "kda_gate_chunk_cumsum_vector_kernel",
            "kimi_gate",
        ),
    ]
for _label, _mod in (("glm_n", glm_nvidia), ("glm_a", glm_amd)):
    SPECS += [
        (
            _label + ".recompute_w_u_fwd",
            _mod,
            "recompute_w_u_fwd",
            "recompute_w_u_fwd_kernel",
            "kda_wy",
        ),
        (
            _label + ".chunk_gla_fwd_o_gk",
            _mod,
            "chunk_gla_fwd_o_gk",
            "chunk_gla_fwd_kernel_o",
            "kda_o",
        ),
        (
            _label + ".fused_kda_gate_chunk_cumsum",
            _mod,
            "fused_kda_gate_chunk_cumsum",
            "kda_gate_cumsum_fwd_kernel",
            "kda_gate",
        ),
    ]


def _install(monkeypatch, spec):
    _, mod, _, kernel_attr, _ = spec
    recorder = _LauncherRecorder()
    monkeypatch.setattr(mod, kernel_attr, recorder)
    if hasattr(mod, "use_cdna3_launchers"):
        monkeypatch.setattr(mod, "use_cdna3_launchers", False)
    return recorder


def _launched_tensors(recorder):
    out = []
    for _, args, kwargs in recorder.calls:
        for v in list(args) + list(kwargs.values()):
            if isinstance(v, torch.Tensor):
                out.append(v)
    return out


def _valid_varlen():
    cu = torch.tensor([0, 32, 64], dtype=torch.int32)
    ci = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
    return cu, ci


def _call(fn, kwargs, cu, ci):
    args = dict(kwargs)
    args["cu_seqlens"] = cu
    args["chunk_indices"] = ci
    return fn(**args)


@pytest.mark.parametrize("spec", SPECS, ids=[s[0] for s in SPECS])
def test_strided_operands_are_materialized(monkeypatch, spec):
    _, mod, fn_name, _, kw_key = spec
    fn = getattr(mod, fn_name)
    recorder = _install(monkeypatch, spec)
    kwargs = {k: (_stride_view(v) if isinstance(v, torch.Tensor) else v)
              for k, v in _base_kwargs(kw_key).items()}
    fn(**kwargs)
    assert len(recorder.calls) == 1
    assert all(t.is_contiguous() for t in _launched_tensors(recorder))


@pytest.mark.parametrize("spec", SPECS, ids=[s[0] for s in SPECS])
def test_valid_dense_and_varlen_launch(monkeypatch, spec):
    _, mod, fn_name, _, kw_key = spec
    fn = getattr(mod, fn_name)
    recorder = _install(monkeypatch, spec)
    kwargs = _base_kwargs(kw_key)
    cu, ci = _valid_varlen()
    fn(**kwargs)
    _call(fn, kwargs, cu, None)
    _call(fn, kwargs, cu, ci)
    assert len(recorder.calls) == 3


@pytest.mark.parametrize("spec", SPECS, ids=[s[0] for s in SPECS])
def test_invalid_varlen_metadata_rejected(monkeypatch, spec):
    _, mod, fn_name, _, kw_key = spec
    fn = getattr(mod, fn_name)
    recorder = _install(monkeypatch, spec)
    kwargs = _base_kwargs(kw_key)
    cu, ci = _valid_varlen()
    bad_cases = [
        (torch.tensor([[0, 64]], dtype=torch.int32), None),
        (torch.tensor([0], dtype=torch.int32), None),
        (torch.tensor([0.0, 64.0]), None),
        (torch.tensor([1, 64], dtype=torch.int32), None),
        (torch.tensor([0, 32, 64, 48], dtype=torch.int32), None),
        (cu, torch.tensor([0, 0], dtype=torch.int32)),
        (cu, torch.zeros((2, 3), dtype=torch.int32)),
        (cu, torch.tensor([[0, 0]], dtype=torch.int32)),
        (cu, torch.tensor([[0, 0], [1, 0], [2, 0]], dtype=torch.int32)),
    ]
    for bad_cu, bad_ci in bad_cases:
        with pytest.raises(ValueError):
            _call(fn, kwargs, bad_cu, bad_ci)
    assert recorder.calls == []

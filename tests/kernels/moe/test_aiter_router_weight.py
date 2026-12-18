# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router-weight application contract for the AITER modular MoE experts.

The AITER kernels apply the top-1 router weight at GEMM1 (`doweight_stage1`
or tkw1), so the prepare step must leave the input unweighted. This runs the
real modular kernel with a CPU/GPU reference implementation in place of the
external AITER kernels.
"""

import importlib.util
import sys
import types
from enum import Enum

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterFp8ChannelExperts,
    AiterUnquantizedExperts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.platforms import current_platform

DEVICE = current_platform.device_type


class _GateMode(Enum):
    INTERLEAVE = "interleave"
    SEPARATED = "separated"


def _fake_aiter_moe(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *args,
    doweight_stage1=False,
    output_dtype=None,
    **kwargs,
):
    """Top-1 AITER fused MoE: `doweight_stage1` scales the FC1 output,
    otherwise the FC2 output is scaled."""
    out = torch.zeros(
        hidden_states.shape[0],
        w2.shape[1],
        dtype=torch.float32,
        device=hidden_states.device,
    )
    weights = topk_weights.to(torch.float32)
    for token in range(hidden_states.shape[0]):
        expert = int(topk_ids[token, 0].item())
        x = hidden_states[token].float()
        gate_up = x @ w1[expert].float().t()
        if doweight_stage1:
            gate_up = gate_up * weights[token, 0]
        gate, up = gate_up.chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate) * up
        y = act @ w2[expert].float().t()
        if not doweight_stage1:
            y = y * weights[token, 0]
        out[token] = y
    return out.to(output_dtype or hidden_states.dtype)


def _fake_tkw1(hidden_states, w1, w2, topk_weights, topk_ids, *args, **kwargs):
    return _fake_aiter_moe(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        doweight_stage1=True,
        output_dtype=hidden_states.dtype,
    )


def _fake_reference(x, w1, w2, topk_weights, topk_ids, weight_twice):
    out = torch.zeros(x.shape[0], w2.shape[1], dtype=torch.float32, device=x.device)
    for token in range(x.shape[0]):
        expert = int(topk_ids[token, 0].item())
        weight = float(topk_weights[token, 0])
        if weight_twice:
            weight *= weight
        gate_up = (x[token].float() * weight) @ w1[expert].float().t()
        gate, up = gate_up.chunk(2, dim=-1)
        out[token] = (torch.nn.functional.silu(gate) * up) @ w2[expert].float().t()
    return out


@pytest.fixture
def fake_aiter_kernels(monkeypatch):
    _install_aiter_stub(monkeypatch)
    monkeypatch.setattr(rocm_aiter_ops, "fused_moe", staticmethod(_fake_aiter_moe))
    monkeypatch.setattr(rocm_aiter_ops, "asm_moe_tkw1", staticmethod(_fake_tkw1))
    monkeypatch.setattr(
        rocm_aiter_ops,
        "get_aiter_activation_type",
        staticmethod(lambda name: 1),
    )


def _install_aiter_stub(monkeypatch):
    if importlib.util.find_spec("aiter") is not None:
        return
    names = ("aiter", "aiter.ops", "aiter.ops.flydsl", "aiter.ops.flydsl.moe_common")
    for name in names:
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["aiter.ops.flydsl.moe_common"].GateMode = _GateMode


def _make_moe_config(num_experts, hidden_dim, intermediate_size):
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=1,
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=torch.device(DEVICE),
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=64,
    )


@pytest.mark.parametrize(
    "experts_cls",
    [AiterUnquantizedExperts, AiterFp8ChannelExperts],
)
def test_aiter_router_weight_applied_once(
    experts_cls, fake_aiter_kernels, workspace_init
):
    torch.manual_seed(0)
    num_tokens, hidden_dim, intermediate_size, num_experts = 8, 32, 16, 4
    x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device=DEVICE)
    w1 = (
        torch.randn(
            num_experts,
            2 * intermediate_size,
            hidden_dim,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        * 0.2
    )
    w2 = (
        torch.randn(
            num_experts,
            hidden_dim,
            intermediate_size,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        * 0.2
    )
    # Llama-4 top-1 routing: sigmoid of the top logit.
    topk_weights, topk_ids = torch.topk(
        torch.randn(num_tokens, num_experts, device=DEVICE) * 2, 1
    )
    topk_weights = topk_weights.sigmoid()
    topk_ids = topk_ids.to(torch.int32)

    if experts_cls is AiterUnquantizedExperts:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
    else:
        quant_config = fp8_w8a8_moe_quant_config(
            w1_scale=torch.ones(num_experts, 2 * intermediate_size, device=DEVICE),
            w2_scale=torch.ones(num_experts, hidden_dim, device=DEVICE),
            per_act_token_quant=True,
            per_out_ch_quant=True,
        )
    experts = experts_cls(
        _make_moe_config(num_experts, hidden_dim, intermediate_size),
        quant_config,
    )
    kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)
    out = kernel.apply(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        MoEActivation.SILU,
        num_experts,
        None,
        True,
    )
    ref_once = _fake_reference(x, w1, w2, topk_weights, topk_ids, weight_twice=False)
    err_once = ((out.float() - ref_once).norm() / ref_once.norm()).item()
    assert err_once < 0.02, f"router weight applied more than once: {err_once:.4f}"

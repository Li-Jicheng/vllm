# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout guards for the Inkling fused norm wrappers.

The kernels index the inner dimension and the 1-D weights with unit stride, so
the wrappers must reject views whose inner stride is not 1 instead of silently
reading the wrong elements.
"""

import pytest
import torch

from vllm.models.inkling.amd.ops import norm as amd_norm
from vllm.models.inkling.nvidia.ops import norm as nvidia_norm

_NORM_MODULES = [nvidia_norm, amd_norm]
_NORM_MODULE_IDS = ["nvidia", "amd"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _strided_2d(rows: int, cols: int) -> torch.Tensor:
    return torch.randn(rows, 4 * cols, device=DEVICE)[:, ::4]


def _strided_1d(n: int) -> torch.Tensor:
    return torch.randn(4 * n, device=DEVICE)[::4]


@pytest.mark.parametrize("mod", _NORM_MODULES, ids=_NORM_MODULE_IDS)
def test_rmsnorm_rejects_non_unit_inner_stride(mod) -> None:
    rows, cols = 2, 64
    x = torch.randn(rows, cols, device=DEVICE)
    weight = torch.randn(cols, device=DEVICE)

    with pytest.raises(AssertionError):
        mod.rmsnorm(_strided_2d(rows, cols), weight, 1e-6)
    with pytest.raises(AssertionError):
        mod.rmsnorm(x, _strided_1d(cols), 1e-6)


@pytest.mark.parametrize("mod", _NORM_MODULES, ids=_NORM_MODULE_IDS)
def test_add_rmsnorm_rejects_non_unit_inner_stride(mod) -> None:
    rows, cols = 2, 64
    residual = torch.randn(rows, cols, device=DEVICE)
    delta = torch.randn(rows, cols, device=DEVICE)
    weight = torch.randn(cols, device=DEVICE)

    with pytest.raises(AssertionError):
        mod.add_rmsnorm(_strided_2d(rows, cols), delta, weight, 1e-6)
    with pytest.raises(AssertionError):
        mod.add_rmsnorm(residual, _strided_2d(rows, cols), weight, 1e-6)
    with pytest.raises(AssertionError):
        mod.add_rmsnorm(residual, delta, _strided_1d(cols), 1e-6)


@pytest.mark.parametrize("mod", _NORM_MODULES, ids=_NORM_MODULE_IDS)
def test_embed_rmsnorm_rejects_non_unit_inner_stride(mod) -> None:
    vocab, cols, rows = 16, 64, 4
    ids = torch.randint(0, vocab, (rows,), dtype=torch.int32, device=DEVICE)
    table = torch.randn(vocab, cols, device=DEVICE)
    weight = torch.randn(cols, device=DEVICE)

    with pytest.raises(AssertionError):
        mod.embed_rmsnorm(ids, _strided_2d(vocab, cols), weight, 1e-6)
    with pytest.raises(AssertionError):
        mod.embed_rmsnorm(ids, table, _strided_1d(cols), 1e-6)
    with pytest.raises(AssertionError):
        mod.embed_rmsnorm(ids, table, weight, 1e-6, chain_weight=_strided_1d(cols))
    with pytest.raises(AssertionError):
        mod.embed_rmsnorm(ids.repeat_interleave(2)[::2], table, weight, 1e-6)


@pytest.mark.parametrize("mod", _NORM_MODULES, ids=_NORM_MODULE_IDS)
def test_embed_dual_rmsnorm_cat_rejects_non_unit_inner_stride(mod) -> None:
    rows, cols, vocab = 2, 64, 16
    hidden = torch.randn(rows, cols, device=DEVICE)
    hidden_weight = torch.randn(cols, device=DEVICE)
    embed_weight = torch.randn(cols, device=DEVICE)
    embeds = torch.randn(rows, cols, device=DEVICE)
    ids = torch.randint(0, vocab, (rows,), dtype=torch.int32, device=DEVICE)

    with pytest.raises(AssertionError):
        mod.embed_dual_rmsnorm_cat(
            _strided_2d(rows, cols), hidden_weight, embed_weight, 1e-6, embeds=embeds
        )
    with pytest.raises(AssertionError):
        mod.embed_dual_rmsnorm_cat(
            hidden, _strided_1d(cols), embed_weight, 1e-6, embeds=embeds
        )
    with pytest.raises(AssertionError):
        mod.embed_dual_rmsnorm_cat(
            hidden, hidden_weight, _strided_1d(cols), 1e-6, embeds=embeds
        )
    with pytest.raises(AssertionError):
        mod.embed_dual_rmsnorm_cat(
            hidden,
            hidden_weight,
            embed_weight,
            1e-6,
            embeds=_strided_2d(rows, cols),
        )
    with pytest.raises(AssertionError):
        mod.embed_dual_rmsnorm_cat(
            hidden,
            hidden_weight,
            embed_weight,
            1e-6,
            embeds=embeds,
            pre_norm_weight=_strided_1d(cols),
        )
    with pytest.raises(AssertionError):
        mod.embed_dual_rmsnorm_cat(
            hidden,
            hidden_weight,
            embed_weight,
            1e-6,
            input_ids=ids,
            embed_table=_strided_2d(vocab, cols),
        )

"""The in-place w13 block layout of the SM90 fused routed experts, and the layer gate's negative branches."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.moe import routed_moe_fp8_sm90 as k
from sglang.srt.layers.moe import routed_moe_fp8_sm90 as gate
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# The permutation is per expert; two experts show it stays inside each one.
NUM_EXPERTS = 2


def _indexed_w13() -> torch.Tensor:
    n = NUM_EXPERTS * 2 * k.INTER * k.HIDDEN
    return torch.arange(n, dtype=torch.int64).view(NUM_EXPERTS, 2 * k.INTER, k.HIDDEN)


def test_block_layout_is_what_the_kernels_address():
    """Block (e * 4 + t) * 16 + kb holds gate rows t * 128 + r, then up rows 512 + t * 128 + r, over columns
    kb * 128 + c: the addresses the kernels compute by hand."""
    w13 = _indexed_w13()
    original = w13.clone()
    k.relayout_w13_(w13)
    blocks = w13.view(NUM_EXPERTS * 4 * 16, 256, 128)
    e, t, kb = 1, 2, 5
    block = blocks[(e * 4 + t) * 16 + kb]
    cols = slice(kb * 128, kb * 128 + 128)
    assert torch.equal(block[:128], original[e, t * 128 : t * 128 + 128, cols])
    up = k.INTER + t * 128
    assert torch.equal(block[128:], original[e, up : up + 128, cols])
    k.restore_w13_(w13)
    assert torch.equal(w13, original)


def test_loader_writes_through_a_blocked_layer():
    """A shard written into a blocked w13 ends up as if written before the re-layout; other params are untouched."""
    expected = _indexed_w13()
    shard = -torch.arange(k.INTER * k.HIDDEN, dtype=torch.int64).view(k.INTER, k.HIDDEN)
    expected[1, : k.INTER].copy_(shard)
    k.relayout_w13_(expected)

    w13 = torch.nn.Parameter(_indexed_w13(), requires_grad=False)
    k.relayout_w13_(w13.data)
    scale = torch.nn.Parameter(torch.zeros(NUM_EXPERTS, 8, 16), requires_grad=False)
    layer = SimpleNamespace(_w13_blocked=True, w13_weight=w13)
    with gate.w13_checkpoint_layout(layer, w13, 1):
        w13.data[1].narrow(0, 0, k.INTER).copy_(shard)
    assert torch.equal(w13.data, expected)
    with gate.w13_checkpoint_layout(layer, scale, 1):
        assert torch.equal(w13.data, expected)


def _runner_config(**overrides) -> MoeRunnerConfig:
    cfg = dict(
        num_experts=256,
        num_local_experts=256,
        top_k=8,
        num_fused_shared_experts=0,
        activation="silu",
        is_gated=True,
        inplace=False,
    )
    cfg.update(overrides)
    return MoeRunnerConfig(**cfg)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(top_k=6),
        dict(num_fused_shared_experts=1),
        dict(activation="gelu"),
        dict(is_gated=False),
        dict(swiglu_limit=7.0),
        dict(gemm1_alpha=1.702),
        dict(gemm1_clamp_limit=7.0),
        dict(routed_scaling_factor=2.5),
        dict(apply_router_weight_on_input=True),
        dict(no_combine=True),
        dict(inplace=True),
    ],
    ids=lambda o: next(iter(o)),
)
def test_runner_configs_the_kernels_do_not_compute_keep_the_gate_off(overrides):
    """Each override changes what the experts compute, so it turns the gate off; the base config passes."""
    assert gate._runner_config_reason(_runner_config()) is None
    assert gate._runner_config_reason(_runner_config(**overrides)) is not None

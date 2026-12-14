"""SM90 fused routed experts (E=256, top-8, H=2048, I=512, 128x128 block FP8) against Triton `fused_experts`."""

import os

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

E, TOPK, HIDDEN, INTER = 256, 8, 2048, 512

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SM90 only",
)


@pytest.fixture(scope="module", autouse=True)
def _runtime_scaffolding():
    """`fused_experts` (the reference) needs global server args and a single-rank TP group."""
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29647")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    if not torch.distributed.is_initialized():
        init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
    if not model_parallel_is_initialized():
        publish_build_topology(tp_size=1, ep_size=1, pp_size=1)
        initialize_model_parallel(backend="gloo")


@pytest.fixture(scope="module")
def weights():
    from sglang.kernels.ops.moe import routed_moe_fp8_sm90 as k

    g = torch.Generator(device="cuda").manual_seed(0)
    w13 = (torch.randn(E, 2 * INTER, HIDDEN, device="cuda", generator=g) * 0.5).to(
        torch.float8_e4m3fn
    )
    w2 = (torch.randn(E, HIDDEN, INTER, device="cuda", generator=g) * 0.5).to(
        torch.float8_e4m3fn
    )
    s13 = torch.rand(E, 2 * INTER // 128, HIDDEN // 128, device="cuda", generator=g)
    s2 = torch.rand(E, HIDDEN // 128, INTER // 128, device="cuda", generator=g)
    s13, s2 = s13 * 0.01 + 1e-3, s2 * 0.01 + 1e-3
    w13_blocked = w13.clone()
    k.relayout_w13_(w13_blocked)
    k.prepare_buffers(torch.device("cuda"))
    return dict(w13=w13, w2=w2, s13=s13, s2=s2, w13b=k.blocked_view(w13_blocked))


def _routing(m: int, *, hot: bool, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(m, E, device="cuda", generator=g)
    # A few hot experts: multi-chunk experts and long sorted segments.
    if hot:
        logits[:, 7] += 4.0
        logits[:, 100] += 2.0
    w, ids = torch.topk(torch.softmax(logits, -1), TOPK, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    x = torch.randn(m, HIDDEN, device="cuda", generator=g).to(torch.bfloat16)
    return x, ids.to(torch.int32).contiguous(), w.float().contiguous()


def _ours(wt, x, ids, tw):
    from sglang.kernels.ops.moe.routed_moe_fp8_sm90 import routed_moe_fp8_sm90

    return routed_moe_fp8_sm90(
        x=x,
        topk_ids=ids,
        topk_weights=tw,
        w13_blocked=wt["w13b"],
        w13_scale=wt["s13"],
        w2=wt["w2"],
        w2_scale=wt["s2"],
    )


def _main_triton(wt, x, ids, tw):
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    config = MoeRunnerConfig(
        num_experts=E,
        num_local_experts=E,
        top_k=TOPK,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        params_dtype=torch.bfloat16,
        activation="silu",
        inplace=False,
    )
    return fused_experts(
        x.clone(),
        wt["w13"],
        wt["w2"],
        StandardTopKOutput(topk_weights=tw, topk_ids=ids, router_logits=None),
        config,
        use_fp8_w8a8=True,
        w1_scale=wt["s13"],
        w2_scale=wt["s2"],
        block_shape=[128, 128],
    )


def _fp32_reference(wt, x, ids, tw):
    w13 = wt["w13"].float() * wt["s13"].repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )
    w2 = wt["w2"].float() * wt["s2"].repeat_interleave(128, 1).repeat_interleave(128, 2)
    out = torch.zeros(x.shape[0], HIDDEN, device="cuda")
    xf = x.float()
    for k in range(TOPK):
        for e in ids[:, k].unique().tolist():
            rows = (ids[:, k] == e).nonzero().squeeze(1)
            h = xf[rows] @ w13[e].t()
            a = torch.nn.functional.silu(h[:, :INTER]) * h[:, INTER:]
            out[rows] += tw[rows, k, None] * (a @ w2[e].t())
    return out


@pytest.mark.parametrize(
    "m", [1, 15, 16, 96, 97, 128, 129, 767, 768, 4096], ids=lambda m: f"M{m}"
)
@pytest.mark.parametrize("hot", [False, True], ids=["uniform", "hot"])
def test_error_no_worse_than_main_triton(weights, m, hot):
    """Each M on either side of a path or tile switch is as accurate as Triton fused_experts."""
    x, ids, tw = _routing(m, hot=hot, seed=m)
    ref = _fp32_reference(weights, x, ids, tw)
    err_ours = (_ours(weights, x, ids, tw).float() - ref).norm() / ref.norm()
    err_main = (_main_triton(weights, x, ids, tw).float() - ref).norm() / ref.norm()
    assert err_ours <= 1.1 * err_main + 1e-3, (float(err_ours), float(err_main))


@pytest.mark.parametrize("m", [24, 512], ids=["align_free", "sorted"])
def test_slots_routed_to_no_expert_contribute_zero(weights, m):
    """A slot with expert id -1 adds nothing to its token, even when its per-slot row holds stale data."""
    x, ids, tw = _routing(m, hot=False, seed=7)
    ids[0, 3] = -1
    ids[-3:, :] = -1
    same_math = _ours(weights, x, ids.clamp(min=0), tw * (ids >= 0))
    _ours(weights, x, ids.clamp(min=0), tw)  # leaves nonzero data in every per-slot row
    out = _ours(weights, x, ids, tw)
    assert torch.equal(out, same_math)
    assert torch.count_nonzero(out[-3:]) == 0


@pytest.mark.parametrize("m", [16, 64, 96, 512], ids=lambda m: f"M{m}")
def test_bitwise_run_to_run_deterministic(weights, m):
    """Repeated calls on identical inputs return identical bits."""
    x, ids, tw = _routing(m, hot=True, seed=3)
    first = _ours(weights, x, ids, tw)
    for _ in range(20):
        assert torch.equal(_ours(weights, x, ids, tw), first)


def test_expert_repeated_within_a_token(weights):
    """A token listing the same expert twice takes the decode path's general compaction branch."""
    x, ids, tw = _routing(32, hot=False, seed=11)
    ids[:, 1] = ids[:, 0]
    ref = _fp32_reference(weights, x, ids, tw)
    err_ours = (_ours(weights, x, ids, tw).float() - ref).norm() / ref.norm()
    err_main = (_main_triton(weights, x, ids, tw).float() - ref).norm() / ref.norm()
    assert err_ours <= 1.1 * err_main + 1e-3, (float(err_ours), float(err_main))


def _deep_gemm_ready() -> bool:
    from sglang.srt.layers.moe.routed_moe_fp8_sm90 import _deep_gemm_ready

    return _deep_gemm_ready()


def _ours_prefill(wt, x, ids, tw):
    from sglang.kernels.ops.moe import routed_moe_fp8_prefill_sm90 as pre
    from sglang.srt.layers.moe.routed_moe_fp8_sm90 import _deep_gemm_down

    pre.prepare_workspace(x.device)
    return pre.routed_moe_fp8_prefill_sm90(
        x=x,
        topk_ids=ids,
        topk_weights=tw,
        w13_blocked=wt["w13b"],
        w13_scale=wt["s13"],
        w2=wt["w2"],
        w2_scale=wt["s2"],
        down_gemm=_deep_gemm_down,
    )


needs_deep_gemm = pytest.mark.skipif(
    not torch.cuda.is_available() or not _deep_gemm_ready(), reason="DeepGEMM JIT"
)


@needs_deep_gemm
@pytest.mark.parametrize("m", [1024, 4096, 4097, 8193], ids=lambda m: f"M{m}")
def test_prefill_error_no_worse_than_main_triton(weights, m):
    """The prefill kernels are as accurate as Triton fused_experts at each path split and a one-row second chunk."""
    x, ids, tw = _routing(m, hot=True, seed=m)
    ref = _fp32_reference(weights, x, ids, tw)
    err_ours = (_ours_prefill(weights, x, ids, tw).float() - ref).norm() / ref.norm()
    err_main = (_main_triton(weights, x, ids, tw).float() - ref).norm() / ref.norm()
    assert err_ours <= 1.1 * err_main + 1e-3, (float(err_ours), float(err_main))


@needs_deep_gemm
@pytest.mark.parametrize("m", [2048, 5000], ids=["triton", "gathered"])
def test_prefill_slots_routed_to_no_expert_contribute_zero(weights, m):
    """A slot with expert id -1 adds nothing to its token on either prefill path, even with stale per-slot rows."""
    x, ids, tw = _routing(m, hot=False, seed=9)
    ids[0, 3] = -1
    ids[-3:, :] = -1
    same_math = _ours_prefill(weights, x, ids.clamp(min=0), tw * (ids >= 0))
    # Leaves nonzero data in every per-slot row.
    _ours_prefill(weights, x, ids.clamp(min=0), tw)
    out = _ours_prefill(weights, x, ids, tw)
    assert torch.equal(out, same_math)
    assert torch.count_nonzero(out[-3:]) == 0


@needs_deep_gemm
@pytest.mark.parametrize("m", [4096, 8192], ids=lambda m: f"M{m}")
def test_prefill_bitwise_run_to_run_deterministic(weights, m):
    """Repeated prefill calls on identical inputs return identical bits."""
    x, ids, tw = _routing(m, hot=True, seed=5)
    first = _ours_prefill(weights, x, ids, tw)
    for _ in range(10):
        assert torch.equal(_ours_prefill(weights, x, ids, tw), first)

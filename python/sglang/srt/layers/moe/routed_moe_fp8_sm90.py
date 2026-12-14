"""SM90 fused routed experts for the E=256 / top-8 / hidden 2048 / intermediate 512 block-FP8 MoE.

A gated layer keeps w13 in the kernels' block layout, so no checkpoint-layout kernel can serve it. `layer._w13_blocked`
is the only record of which layout w13 holds; weight updates restore it or write through it.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.topk import StandardTopKOutput

logger = logging.getLogger(__name__)

# Measured on H200 (132 SMs) only; also admits H100 SXM / H800, excludes H20, H100 PCIe and MIG slices.
MIN_NUM_SMS = 132

# The one shape the kernels serve (sglang.kernels.ops.moe.routed_moe_fp8_sm90).
_E, _TOPK, _HIDDEN, _INTER = 256, 8, 2048, 512
_W13_SHAPE = (_E, 2 * _INTER, _HIDDEN)
_W2_SHAPE = (_E, _HIDDEN, _INTER)
_W13_SCALE_SHAPE = (_E, 2 * _INTER // 128, _HIDDEN // 128)
_W2_SCALE_SHAPE = (_E, _HIDDEN // 128, _INTER // 128)


# Measured on H200: the prefill kernels win from 1024 rows (1.03x vs Triton fused_experts);
# the decode kernels are at 1.0x at 960 rows.
PREFILL_MIN_M = 1024


def _kernels():
    # FusedMoE imports this module on every platform; the kernels need Triton on SM90.
    from sglang.kernels.ops.moe import routed_moe_fp8_sm90

    return routed_moe_fp8_sm90


def _prefill_kernels():
    from sglang.kernels.ops.moe import routed_moe_fp8_prefill_sm90

    return routed_moe_fp8_prefill_sm90


def _deep_gemm_ready() -> bool:
    # The prefill kernels hand the down GEMM to DeepGEMM's m-grouped contiguous layout with 128-row segments.
    from sglang.srt.layers import deep_gemm_wrapper

    if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        return False
    from sglang.srt.layers.deep_gemm_wrapper.compile_utils import (
        contiguous_m_alignment,
    )

    return contiguous_m_alignment() == 128


def _compile_deep_gemm_down(layer: FusedMoE) -> None:
    # The wrapper compiles the shape for every M on its first call; do it here, before KV sizing and graph warm-up.
    device = layer.w13_weight.device
    if device.index in _DEEP_GEMM_DOWN_COMPILED:
        return
    rows = 128
    _deep_gemm_down(
        a2=torch.zeros((rows, _INTER), dtype=torch.float8_e4m3fn, device=device),
        a2_scale=torch.ones(
            (_INTER // 128, rows), dtype=torch.float32, device=device
        ).t(),
        w2=layer.w2_weight.data,
        w2_scale=layer.w2_weight_scale_inv.data,
        out=torch.empty((rows, _HIDDEN), dtype=torch.bfloat16, device=device),
        m_indices=torch.zeros((rows,), dtype=torch.int32, device=device),
    )
    _DEEP_GEMM_DOWN_COMPILED.add(device.index)


# Devices whose DeepGEMM down shape is compiled.
_DEEP_GEMM_DOWN_COMPILED: set = set()


def _deep_gemm_down(*, a2, a2_scale, w2, w2_scale, out, m_indices) -> None:
    from sglang.srt.layers import deep_gemm_wrapper

    deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig(
        (a2, a2_scale), (w2, w2_scale), out, m_indices
    )


_DIRECT_UPDATE_ERROR = (
    "load_format='direct' weight updates write w13 in the checkpoint layout, but this MoE layer keeps it in the "
    "SM90 fused routed-expert block layout; update through the model's weight loader, or restart with "
    "--moe-runner-backend triton."
)


def unsupported_reason(
    *,
    layer: FusedMoE,
    runner_config: MoeRunnerConfig,
    runner_backend_is_auto: bool,
    resolved_runner_is_triton: bool,
    plain_block_fp8: bool,
) -> Optional[str]:
    """Why this layer cannot take the SM90 routed-expert kernels, or None."""
    if not is_cuda():
        return "not CUDA"
    arch = current_arch()
    if not arch.is_sm(9, 0) or arch.num_sms < MIN_NUM_SMS:
        return f"needs SM90 with >= {MIN_NUM_SMS} SMs"
    if not (runner_backend_is_auto and resolved_runner_is_triton):
        return "MoE runner backend is not auto resolving to triton"
    if not plain_block_fp8:
        return "not plain 128x128 block FP8"
    reason = _shape_reason(layer)
    if reason is None:
        reason = _runner_config_reason(runner_config)
    if reason is None:
        reason = _feature_reason(layer)
    return reason


def _shape_reason(layer: FusedMoE) -> Optional[str]:
    for name, shape, dtype in (
        ("w13_weight", _W13_SHAPE, torch.float8_e4m3fn),
        ("w2_weight", _W2_SHAPE, torch.float8_e4m3fn),
        ("w13_weight_scale_inv", _W13_SCALE_SHAPE, torch.float32),
        ("w2_weight_scale_inv", _W2_SCALE_SHAPE, torch.float32),
    ):
        t = getattr(layer, name)
        if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
            return f"{name} is not a contiguous {dtype} {shape}"
    if layer.num_experts != _E or layer.num_local_experts != _E:
        return "not 256 local experts"
    return None


def _runner_config_reason(cfg: MoeRunnerConfig) -> Optional[str]:
    if cfg.top_k != _TOPK or cfg.num_fused_shared_experts:
        return "not top-8 without fused shared experts"
    if cfg.activation != "silu" or not cfg.is_gated:
        return "activation is not gated SiLU"
    if (
        cfg.swiglu_limit is not None
        or cfg.gemm1_alpha is not None
        or cfg.gemm1_clamp_limit is not None
    ):
        return "SwiGLU alpha or clamp"
    if cfg.routed_scaling_factor not in (None, 1.0):
        return "routed scaling factor"
    if cfg.apply_router_weight_on_input or cfg.no_combine or cfg.inplace:
        return "router weight on input, no_combine or inplace"
    return None


def _feature_reason(layer: FusedMoE) -> Optional[str]:
    # Each of these runs, wraps, rebinds or copies w13 in the checkpoint layout outside this module.
    parallel = get_parallel()
    runtime = get_exec()
    if (
        layer.moe_ep_size != 1
        or parallel.moe_dp_size != 1
        or parallel.dwdp_size > 1
        or not get_moe_a2a_backend().is_none()
    ):
        return "expert parallelism, DWDP or an all-to-all backend"
    if (
        runtime.moe.enable_eplb
        or runtime.moe.ep_num_redundant_experts != 0
        or runtime.moe.init_expert_location != "trivial"
    ):
        return "EPLB or a non-trivial expert location"
    if runtime.moe.enable_paged_experts or runtime.moe.kt_weight_path is not None:
        return "paged experts or kt"
    if runtime.offload.cpu_offload_gb != 0 or runtime.offload.offload_group_size > 0:
        return "CPU offload"
    if get_lora().enable_lora or get_lora().lora_paths:
        return "LoRA"
    if runtime.deterministic.enable_deterministic_inference:
        # The kernels are run-to-run deterministic, but the path depends on the batch size.
        return "deterministic inference"
    return None


def log_gate(*, layer_id: Optional[int], reason: Optional[str]) -> None:
    if reason is None:
        logger.info(
            "MoE layer %s: SM90 fused routed-expert kernels on (w13 re-laid in place).",
            layer_id,
        )
    elif not reason.startswith(("not CUDA", "needs SM90", "w13_weight", "w2_weight")):
        logger.info(
            "MoE layer %s: SM90 fused routed-expert kernels off: %s.", layer_id, reason
        )


def relayout_w13(layer: FusedMoE) -> None:
    """Re-lay a checkpoint-layout w13 in place; allocate the kernels' buffers and workspace before KV sizing."""
    kernels = _kernels()
    kernels.prepare_buffers(layer.w13_weight.device)
    layer._routed_moe_prefill = _deep_gemm_ready()
    if layer._routed_moe_prefill:
        _prefill_kernels().prepare_workspace(layer.w13_weight.device)
        _compile_deep_gemm_down(layer)
    if layer._w13_blocked:
        return
    kernels.relayout_w13_(layer.w13_weight.data)
    layer._w13_blocked = True
    layer._direct_weight_update_error = _DIRECT_UPDATE_ERROR


def restore_w13(layer: FusedMoE) -> None:
    if not layer._w13_blocked:
        return
    _kernels().restore_w13_(layer.w13_weight.data)
    layer._w13_blocked = False
    layer._direct_weight_update_error = None


@contextlib.contextmanager
def w13_checkpoint_layout(layer: FusedMoE, param: torch.nn.Parameter, expert_id):
    """Give experts `expert_id` (int, or None for all) of a blocked w13 the checkpoint layout while loading."""
    if not (layer._w13_blocked and param is layer.w13_weight):
        yield
        return
    experts = (
        range(param.shape[0]) if expert_id is None else range(expert_id, expert_id + 1)
    )
    kernels = _kernels()
    kernels.restore_w13_(param.data, experts)
    try:
        yield
    finally:
        kernels.relayout_w13_(param.data, experts)


def forward(
    layer: FusedMoE, hidden_states: torch.Tensor, topk_output: StandardTopKOutput
) -> torch.Tensor:
    kernels = _kernels()
    args = dict(
        x=hidden_states,
        topk_ids=topk_output.topk_ids,
        topk_weights=topk_output.topk_weights,
        w13_blocked=kernels.blocked_view(layer.w13_weight.data),
        w13_scale=layer.w13_weight_scale_inv.data,
        w2=layer.w2_weight.data,
        w2_scale=layer.w2_weight_scale_inv.data,
    )
    if layer._routed_moe_prefill and hidden_states.shape[0] >= PREFILL_MIN_M:
        return _prefill_kernels().routed_moe_fp8_prefill_sm90(
            **args, down_gemm=_deep_gemm_down
        )
    return kernels.routed_moe_fp8_sm90(**args)

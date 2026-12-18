"""Mistral 5 on Hopper: packed MXFP4 experts on Marlin (W4A16) with the
soft-clamped squared ReLU, vs a dequantized BF16 reference; the fused
wide-residual boundaries vs the eager ops."""

import types
import unittest

import torch
from torch.nn import Parameter

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=140, stage="base-b", runner_config="1-gpu-large")

E, TOP_K, HIDDEN, INTER, CLAMP, BLOCK = 16, 4, 768, 1024, 16.0, 32
# E2M1 magnitudes by the low three bits; bit 3 is the sign.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _mxfp4_weight(experts, rows, cols):
    """Checkpoint-packed MXFP4 (two E2M1 per byte, first element in the low
    nibble) with row-major UE8M0 block-32 scales, and their dequantization."""
    packed = torch.randint(
        0, 256, (experts, rows, cols // 2), device="cuda", dtype=torch.uint8
    )
    nibbles = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(
        experts, rows, cols
    )
    table = torch.tensor(_E2M1, device="cuda")
    values = table[(nibbles & 7).long()] * torch.where(nibbles >= 8, -1.0, 1.0)
    exponents = torch.randint(
        120, 125, (experts, rows, cols // BLOCK), device="cuda", dtype=torch.uint8
    )
    scale = torch.exp2(exponents.float() - 127.0).repeat_interleave(BLOCK, dim=-1)
    return packed, exponents, values * scale


@unittest.skipUnless(_supported(), "needs SM90")
class TestMxfp4MarlinExperts(CustomTestCase):
    def test_matches_dequantized_reference(self):
        from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.quantization.mistral5_mx import Mxfp4MarlinMoEMethod
        from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
            build_marlin_moe_quant_info,
        )

        torch.manual_seed(0)
        w1, s1, w1_ref = _mxfp4_weight(E, INTER, HIDDEN)
        w2, s2, w2_ref = _mxfp4_weight(E, HIDDEN, INTER)
        config = MoeRunnerConfig(
            num_experts=E,
            num_local_experts=E,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTER,
            top_k=TOP_K,
            activation="relu2",
            is_gated=False,
            gemm1_clamp_limit=CLAMP,
            inplace=False,
        )
        layer = types.SimpleNamespace(
            w13_weight=Parameter(w1, requires_grad=False),
            w13_weight_scale=Parameter(s1, requires_grad=False),
            w2_weight=Parameter(w2, requires_grad=False),
            w2_weight_scale=Parameter(s2, requires_grad=False),
            moe_runner_config=config,
            dispatcher=types.SimpleNamespace(),
        )
        Mxfp4MarlinMoEMethod().process_weights_after_loading(layer)
        runner = MoeRunner(MoeRunnerBackend.MARLIN, config)
        quant_info = build_marlin_moe_quant_info(layer)

        # x scale 8 drives the GEMM1 outputs past the clamp.
        for tokens, x_scale in ((1, 1.0), (37, 1.0), (128, 8.0)):
            x = (torch.randn(tokens, HIDDEN, device="cuda") * x_scale).to(
                torch.bfloat16
            )
            ids = torch.stack(
                [torch.randperm(E, device="cuda")[:TOP_K] for _ in range(tokens)]
            ).to(torch.int32)
            weights = torch.softmax(torch.randn(tokens, TOP_K, device="cuda"), -1)
            dispatch = StandardDispatchOutput(
                hidden_states=x,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(
                    topk_weights=weights,
                    topk_ids=ids,
                    router_logits=torch.zeros(tokens, E, device="cuda"),
                ),
            )
            out = runner.run(dispatch, quant_info).hidden_states.float()

            ref = torch.zeros(tokens, HIDDEN, device="cuda")
            for e in ids.unique().tolist():
                tok, slot = (ids == e).nonzero(as_tuple=True)
                z = x[tok].float() @ w1_ref[e].T
                h = torch.relu(CLAMP * torch.tanh(z / CLAMP)) ** 2
                h = h.bfloat16().float()
                ref.index_add_(0, tok, (h @ w2_ref[e].T) * weights[tok, slot, None])
            rel = ((out - ref).norm() / ref.norm()).item()
            self.assertLess(rel, 2e-2, f"{tokens} tokens, x scale {x_scale}")


# Mistral 5 Flash trunk widths, the only shape the fused boundary kernel serves.
_WR_CONFIG = types.SimpleNamespace(
    wide_residual_num_streams=3,
    wide_residual_retention_max_forget=0.1,
    hidden_size=5632,
    rms_norm_eps=1e-5,
)


def _wide_residual_modules():
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models.nemotron_shortcut import (
        NemotronShortcutWideResidualConnection,
        NemotronShortcutWideResidualRead,
    )

    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        connections = [
            NemotronShortcutWideResidualConnection(_WR_CONFIG).cuda() for _ in range(6)
        ]
        readers = [
            NemotronShortcutWideResidualRead(_WR_CONFIG).cuda() for _ in range(2)
        ]
        norms = [RMSNorm(_WR_CONFIG.hidden_size, eps=1e-5).cuda() for _ in range(8)]
    finally:
        torch.set_default_dtype(default_dtype)
    with torch.no_grad():
        for module in connections + readers:
            for logit in module.parameters():
                logit.copy_(torch.randn_like(logit) * 2)
            module.cache_coefficients(torch.bfloat16)
        for norm in norms:
            norm.weight.copy_(1 + 0.2 * torch.randn_like(norm.weight))
    return connections, readers, norms


def _forward_plan(connections, readers, norms):
    """The boundaries of a [single-branch, MoE, MoE, single-branch] stack:
    G0, G2, G1, G2a, G1, G1a, G1 (the last one the final readout)."""
    c, r, n = connections, readers, norms
    moe_reads = ((r[0], n[1]), (c[1], n[2]))
    return [
        (None, False, ((c[0], n[0]),)),
        (c[0], False, moe_reads),
        (c[1], False, ((c[2], n[3]),)),
        (c[2], True, ((r[1], n[4]), (c[3], n[5]))),
        (c[3], False, ((c[4], n[6]),)),
        (c[4], True, ((c[5], n[7]),)),
        (c[5], False, ((r[1], n[0]),)),
    ]


def _run_boundaries(plan, streams, updates, updates2, fused_group):
    from sglang.srt.models.nemotron_shortcut import wide_residual_boundary

    outputs = []
    for step, (connection, moe, reads) in enumerate(plan):
        streams, normed = wide_residual_boundary(
            streams,
            connection=connection,
            update=None if connection is None else updates[step],
            update2=updates2[step] if moe else None,
            reads=reads,
            fused_group=fused_group,
        )
        outputs += [streams, *normed]
    return outputs


@unittest.skipUnless(_supported(), "needs SM90")
class TestFusedWideResidualBoundary(CustomTestCase):
    def setUp(self):
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", tp_size=1), role="test")

    def test_fused_boundaries_match_eager_bit_for_bit(self):
        """Decode and prefill outputs must not change when the wide residual is
        fused: every boundary kind gives the eager streams and normed branch inputs
        bit for bit, eagerly, replayed from a CUDA graph, and on an idle DP rank."""
        from sglang.srt.models.nemotron_shortcut import _fused_wide_residual_group

        fused_group = _fused_wide_residual_group(_WR_CONFIG, torch.bfloat16)
        self.assertIsNotNone(fused_group)
        torch.manual_seed(0)
        plan = _forward_plan(*_wide_residual_modules())
        width = 3 * _WR_CONFIG.hidden_size

        def inputs(tokens):
            streams = torch.randn(tokens, width, device="cuda").bfloat16()
            updates = torch.randn(len(plan), tokens, width // 3, device="cuda")
            updates2 = torch.randn(len(plan), tokens, width // 3, device="cuda")
            return streams, updates.bfloat16(), updates2.bfloat16()

        def assert_bitwise(fused, eager, label):
            self.assertEqual(len(fused), len(eager))
            for index, (got, want) in enumerate(zip(fused, eager)):
                self.assertEqual(got.shape, want.shape, f"{label} output {index}")
                self.assertTrue(
                    torch.equal(got.view(torch.int16), want.view(torch.int16)),
                    f"{label} output {index}",
                )

        for tokens in (0, 1, 3, 64):
            args = inputs(tokens)
            assert_bitwise(
                _run_boundaries(plan, *args, fused_group),
                _run_boundaries(plan, *args, None),
                f"T={tokens} eager",
            )
            if tokens == 0:
                continue
            static = inputs(tokens)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = _run_boundaries(plan, *static, fused_group)
            for buffer, value in zip(static, inputs(tokens)):
                buffer.copy_(value)
            graph.replay()
            assert_bitwise(
                captured,
                _run_boundaries(plan, *static, None),
                f"T={tokens} graph",
            )


if __name__ == "__main__":
    unittest.main()

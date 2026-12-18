"""Mistral 5 on Hopper: packed MXFP4 experts on Marlin (W4A16) with the
soft-clamped squared ReLU, vs a dequantized BF16 reference."""

import types
import unittest

import torch
from torch.nn import Parameter

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")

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


if __name__ == "__main__":
    unittest.main()

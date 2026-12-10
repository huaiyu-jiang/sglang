"""The Bailing MoE V3 router gate on an fp32 gate that holds bf16 values.

Prefill-sized batches compute the logits from a bf16 copy of the gate on tensor
cores (fp32 accumulation and output). The copy must follow every weight load in
place, and a gate with real fp32 values must keep the fp32 GEMM.
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.router_gate_matvec import ROUTER_GATE_MATVEC_MAX_M
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _direct_weight_update_error,
)
from sglang.srt.models.bailing_moe_v3 import BailingMoEGate
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

# Ling-3.2-flash: 512 routed experts, hidden size 4096.
_NUM_EXPERTS = 512
_HIDDEN = 4096
_PREFILL_M = 4 * ROUTER_GATE_MATVEC_MAX_M


def _gate(weight: torch.Tensor) -> BailingMoEGate:
    config = SimpleNamespace(
        num_experts=_NUM_EXPERTS,
        hidden_size=_HIDDEN,
        moe_router_enable_expert_bias=True,
    )
    gate = BailingMoEGate(config, params_dtype=torch.float32).cuda()
    gate.weight.data.copy_(weight)
    return gate


def _bf16_values(seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(_NUM_EXPERTS, _HIDDEN, device="cuda", generator=g) * 0.02
    return w.to(torch.bfloat16).float()


def _hidden(m: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(7)
    return torch.randn(m, _HIDDEN, device="cuda", generator=g).to(torch.bfloat16)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestBailingMoeV3RouterGate(CustomTestCase):
    def test_prefill_logits_follow_weight_loads_on_the_bf16_copy(self):
        x = _hidden(_PREFILL_M)
        gate = _gate(_bf16_values(seed=0))
        gate.sync_bf16_weight()
        copy_ptr = gate.weight_bf16.data_ptr()
        self.assertIsNotNone(_direct_weight_update_error(torch.nn.Sequential(gate)))

        # A later load writes the parameter in place, then syncs again.
        new_weight = _bf16_values(seed=1)
        gate.weight.data.copy_(new_weight)
        gate.sync_bf16_weight()
        self.assertEqual(gate.weight_bf16.data_ptr(), copy_ptr)

        logits = gate(x)
        self.assertEqual(logits.dtype, torch.float32)
        expected = torch.mm(
            x, new_weight.to(torch.bfloat16).t(), out_dtype=torch.float32
        )
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        reference = (x.double() @ new_weight.double().t()).float()
        torch.testing.assert_close(logits, reference, rtol=1e-5, atol=1e-5)

    def test_gate_with_fp32_values_keeps_the_fp32_gemm(self):
        x = _hidden(_PREFILL_M)
        g = torch.Generator(device="cuda").manual_seed(2)
        weight = torch.randn(_NUM_EXPERTS, _HIDDEN, device="cuda", generator=g)
        gate = _gate(weight * 0.02)
        gate.sync_bf16_weight()

        self.assertIsNone(gate.weight_bf16)
        self.assertIsNone(_direct_weight_update_error(torch.nn.Sequential(gate)))
        expected = F.linear(x.float(), gate.weight)
        torch.testing.assert_close(gate(x), expected, rtol=0, atol=0)

    def test_load_of_fp32_values_into_a_bf16_gate_is_rejected(self):
        gate = _gate(_bf16_values(seed=0))
        gate.sync_bf16_weight()
        gate.weight.data.add_(1e-6)
        with self.assertRaises(RuntimeError):
            gate.sync_bf16_weight()


if __name__ == "__main__":
    unittest.main()

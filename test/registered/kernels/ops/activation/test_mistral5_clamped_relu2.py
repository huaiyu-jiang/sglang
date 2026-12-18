"""The Mistral 5 soft-clamped squared ReLU kernel on Hopper must stay bit-exact
to the eager ops it replaces, for every bf16 input, at any size, in place and
under CUDA graph capture."""

import unittest

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")

CLAMP = 16.0


def _supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _eager(x: torch.Tensor) -> torch.Tensor:
    y = (CLAMP * torch.tanh(x.float() / CLAMP)).to(x.dtype)
    return torch.square(F.relu(y))


def _assert_bits_equal(test, out, ref, msg):
    nan = torch.isnan(ref)
    test.assertTrue(torch.equal(torch.isnan(out), nan), msg)
    test.assertTrue(
        torch.equal(out[~nan].view(torch.int16), ref[~nan].view(torch.int16)), msg
    )


@unittest.skipUnless(_supported(), "needs SM90")
class TestMistral5ClampedRelu2(CustomTestCase):
    def setUp(self):
        from sglang.kernels.ops.activation.mistral5_clamped_relu2 import (
            clamped_relu2,
        )

        self.kernel = clamped_relu2

    def test_every_bf16_input(self):
        x = torch.arange(-(2**15), 2**15, dtype=torch.int32, device="cuda")
        x = x.to(torch.int16).view(torch.bfloat16).reshape(32, 2048)
        _assert_bits_equal(self, self.kernel(x, CLAMP), _eager(x), "all bf16")

    def test_shapes_in_place_and_empty(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        # Decode and prefill rows of the dense MLP (5632), shared and routed
        # experts (1792) at TP4, plus sizes that leave a partial last block.
        for rows, cols in [(1, 5632), (16, 1792), (640, 1792), (8191, 1792), (3, 7)]:
            x = 8 * torch.randn(rows, cols, device="cuda", generator=g)
            x = x.bfloat16()
            ref = _eager(x)
            _assert_bits_equal(self, self.kernel(x, CLAMP), ref, f"{rows}x{cols}")
            out = self.kernel(x, CLAMP, out=x)
            self.assertEqual(out.data_ptr(), x.data_ptr())
            _assert_bits_equal(self, x, ref, f"{rows}x{cols} in place")
        empty = torch.empty(0, 1792, dtype=torch.bfloat16, device="cuda")
        self.assertEqual(self.kernel(empty, CLAMP).shape, (0, 1792))

    def test_cuda_graph_replay(self):
        x = torch.randn(16, 1792, device="cuda").bfloat16()
        self.kernel(x, CLAMP)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self.kernel(x, CLAMP)
        x.copy_(4 * torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        _assert_bits_equal(self, out, _eager(x), "graph replay")


if __name__ == "__main__":
    unittest.main()

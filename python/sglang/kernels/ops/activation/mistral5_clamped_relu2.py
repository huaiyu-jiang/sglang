"""Soft-clamped squared ReLU of Mistral 5, ``relu(16 * tanh(x / 16)) ** 2``, as one
Triton launch on Hopper (bf16 in, bf16 out).

Bit-exact to the eager reference ``square(relu(bf16(16 * tanh(f32(x) / 16))))``:

* tanh is libdevice ``__nv_tanhf`` linked without flush-to-zero, the CUDA math
  library function torch's tanh kernel calls (not ``tanh.approx.f32``). ``x / 16``
  and ``16 * t`` are exact power-of-two scalings.
* relu is ``where(y < 0, 0, y)``, so NaN passes through as in ``F.relu``.
* The square of the bf16 value is exact in fp32 and rounded to bf16 once.

Each program handles ``BLOCK`` contiguous elements of the flattened tensor and
every thread stores only the elements it loaded, so ``out`` may be ``x``. The
kernel waits on the previous grid (PDL) before reading ``x`` and releases its
dependents right away.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

CLAMP_VALUE = 16.0


@triton.jit
def _clamped_relu2(x):
    t = libdevice.tanh(x.to(tl.float32) * 0.0625)
    y = (t * 16.0).to(tl.bfloat16).to(tl.float32)
    r = tl.where(y < 0.0, 0.0, y)
    return (r * r).to(tl.bfloat16)


@triton.jit(do_not_specialize=["n"])
def _clamped_relu2_kernel(X, Y, n, BLOCK: tl.constexpr, TAIL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    # Only a call whose size is not a multiple of BLOCK compiles the tail
    # branch; masking every block would lose the vectorized accesses.
    if not TAIL:
        tl.store(Y + offs, _clamped_relu2(tl.load(X + offs)))
    elif (pid + 1) * BLOCK <= n:
        tl.store(Y + offs, _clamped_relu2(tl.load(X + offs)))
    else:
        mask = offs < n
        x = tl.load(X + offs, mask=mask, other=0.0)
        tl.store(Y + offs, _clamped_relu2(x), mask=mask)


def _config(n: int) -> tuple[int, int]:
    """(BLOCK, num_warps) by element count, tuned on H200. Decode sizes are
    latency bound and fastest at 4 elements per thread; wider blocks win once
    the call is bandwidth bound."""
    if n <= 4 * 1024 * 1024:
        return 1024, 8
    if n <= 16 * 1024 * 1024:
        return 2048, 4
    if n <= 64 * 1024 * 1024:
        return 4096, 4
    return 8192, 8


# After the first JIT launch of a (device, BLOCK, TAIL), launches go through the
# compiled kernel directly; the JIT's per-call argument binding costs more host
# time than the kernel at decode sizes. Nothing it specializes on can change
# within a key: n is not specialized, the dtypes are checked and both pointers
# must be 16-byte aligned (others take the JIT path).
_LAUNCHERS: dict = {}
_get_stream = torch._C._cuda_getCurrentRawStream


def _launch(x: torch.Tensor, out: torch.Tensor, n: int) -> None:
    block, num_warps = _config(n)
    grid = triton.cdiv(n, block)
    tail = n % block != 0
    device = x.get_device()
    aligned = (x.data_ptr() | out.data_ptr()) % 16 == 0
    key = (device, block, tail)
    launcher = _LAUNCHERS.get(key) if aligned else None
    if launcher is None:
        compiled = _clamped_relu2_kernel[(grid,)](
            x,
            out,
            n,
            BLOCK=block,
            TAIL=tail,
            num_warps=num_warps,
            launch_pdl=True,
            enable_reflect_ftz=False,
            enable_fp_fusion=True,
        )
        if aligned:
            _LAUNCHERS[key] = (
                compiled.run,
                compiled.function,
                compiled.packed_metadata,
            )
        return
    run, function, metadata = launcher
    run(grid, 1, 1, _get_stream(device), function, metadata, None, None, None,
        x, out, n, block, tail)  # fmt: skip


def clamped_relu2(
    x: torch.Tensor, clamp_value: float, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``relu(c * tanh(x / c)) ** 2`` of a contiguous bf16 CUDA tensor, c = 16."""
    if clamp_value != CLAMP_VALUE:
        raise ValueError(f"clamp_value must be {CLAMP_VALUE}, got {clamp_value}")
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or not x.is_cuda:
        raise ValueError("x must be a contiguous bf16 CUDA tensor")
    if out is None:
        out = torch.empty_like(x)
    elif (
        out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.shape != x.shape
        or out.device != x.device
    ):
        raise ValueError("out must be a contiguous bf16 tensor shaped like x")
    n = x.numel()
    if n == 0:
        return out
    if n >= 2**31 - 65536:
        raise ValueError("clamped_relu2 handles fewer than 2^31 elements")
    _launch(x, out, n)
    return out

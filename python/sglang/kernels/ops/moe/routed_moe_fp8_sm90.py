"""Fused routed experts for one block-FP8 MoE shape on SM90.

Coverage: E=256 local experts, top-8, hidden 2048, intermediate 512, gated SiLU without clamp, 128x128 block FP8
e4m3 weights with fp32 scales, router weight on the output, no bias, bf16 x, int32 topk_ids (-1 = no expert) and
fp32 topk_weights; anything else is rejected (Triton fused_experts serves every other shape). w13 must be in the
`relayout_w13_` block layout. Grids depend only on M (CUDA-graph safe) and outputs are run-to-run deterministic;
the persistent per-device buffers allow one call at a time per device.
"""

from __future__ import annotations

import collections
from typing import Dict

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

E, TOPK, HIDDEN, INTER = 256, 8, 2048, 512
GROUP = 128
FP8 = torch.float8_e4m3fn
QEPS = 1e-10
# Measured on H200: the two paths cross over between 96 and 128 rows.
DECODE_MAX_M = 96
# Polls before a spin-wait traps, so a protocol bug becomes a launch error instead of a hang.
SPIN_CAP = 1 << 24
# Rows per sorted-path call; bounds the per-block counters, larger M runs in chunks.
SORTED_MAX_M = 32768

_CACHE: Dict[tuple, object] = {}


def _decode_cfg(M: int) -> dict:
    # Measured on H200. Below 16 rows: 64 + 64 channel up tiles, activation quantized in the down main loop.
    if M < 16:
        return dict(bn_up=128, st_up=4, w_up=4, bn_d=128, st_d=3, w_d=4)
    return dict(bn_up=256, st_up=3, w_up=4, bn_d=128, st_d=2, w_d=4)


@triton.jit
def _quant_rows(v, QEPS: tl.constexpr):
    """fp32 [R, 128] -> (fp8 [R, 128], fp32 dequant scale [R]); bit-matches sglang's per_token_group_quant_fp8."""
    a = tl.maximum(tl.max(tl.abs(v), axis=1), QEPS)
    inv = tl.math.div_rn(tl.full(a.shape, 1.0, tl.float32), a) * 448.0
    q = v * inv[:, None]
    q = tl.minimum(tl.maximum(q, -448.0), 448.0).to(tl.float8e4nv)
    return q, a * (1.0 / 448.0)


@triton.jit
def _trap_if(cond):
    """Trap when cond is true, so a protocol bug is a launch error instead of a hang."""
    if cond:
        tl.inline_asm_elementwise(
            "trap;", "=r,r", [cond.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _spin_ge(ptr, target, SPIN_CAP: tl.constexpr):
    """Acquire-poll *ptr until >= target; traps after SPIN_CAP polls."""
    v = tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
    n = 0
    while v < target:
        v = tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
        n += 1
        _trap_if(n > SPIN_CAP)
    tl.debug_barrier()


@triton.jit
def _route_slots(
    ids_ptr,
    sync_ptr,
    ovl_ptr,
    scr_ptr,
    v,
    numel,
    nmain,
    register,
    NP: tl.constexpr,
    BM: tl.constexpr,
    TOPK_: tl.constexpr,
    FIRST_OCC: tl.constexpr,
    WAIT_REG: tl.constexpr,
    SPIN_CAP: tl.constexpr,
    pf_ptr=None,
    pf_stride=0,
    PF_ROWS: tl.constexpr = 0,
    PF_K: tl.constexpr = 0,
):
    """Map virtual chunk v to (expert, ascending flat slots of its rows [ch*BM, ch*BM + BM), slot count, chunks).

    v < nmain is chunk 0 of expert v (or, with FIRST_OCC, of the expert whose first flat slot is v); v >= nmain is
    an overflow chunk from the work list the main CTAs fill. sync_ptr: [work-list length, main CTAs registered].
    """
    MP: tl.constexpr = NP // TOPK_
    mrow = tl.arange(0, MP)
    kcol = tl.arange(0, TOPK_)
    flat = mrow[:, None] * TOPK_ + kcol[None, :]  # [MP, TOPK] flat slot index
    ids = tl.load(ids_ptr + flat, mask=flat < numel, other=-1, cache_modifier=".cg")
    if v < nmain:
        if FIRST_OCC:
            e = tl.load(ids_ptr + v, cache_modifier=".cg")
        else:
            e = v
        ch = 0
    else:
        if WAIT_REG:
            _spin_ge(sync_ptr + 1, nmain, SPIN_CAP)
        nov = tl.atomic_add(sync_ptr, 0, sem="acquire", scope="gpu")
        j = v - nmain
        e = tl.load(ovl_ptr + 2 * j, mask=j < nov, other=-1, cache_modifier=".cg")
        ch = tl.load(ovl_ptr + 2 * j + 1, mask=j < nov, other=0, cache_modifier=".cg")
    hit2 = (ids == e) & (e >= 0)
    hi2 = hit2.to(tl.int32)
    has = tl.max(hi2, 1)  # token routes to e
    c = tl.sum(
        tl.sum(hi2, 1), 0
    )  # slots of e (= tokens of e unless a row repeats an expert)
    c_tok = tl.sum(has, 0)
    if FIRST_OCC:
        if v < nmain:
            first = tl.min(tl.min(tl.where(hit2, flat, NP), 1), 0)
            c = tl.where(first == v, c, 0)
            c_tok = tl.where(first == v, c_tok, 0)
    if PF_ROWS > 0:
        # Prefetch the first PF_K bytes of this CTA's weight rows into L2 while the routing round trips run.
        if c > 0:
            pr = tl.arange(0, PF_ROWS)
            for kk in tl.static_range(0, PF_K, 128):
                pa = pf_ptr + e.to(tl.int64) * pf_stride + pr.to(tl.int64) + kk
                tl.inline_asm_elementwise(
                    "prefetch.global.L2 [$1];",
                    "=r,l",
                    [pa],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
    nch = (c + BM - 1) // BM
    if register:
        # Chunk-0 CTA of the first N tile: claim the expert's overflow chunks, then register.
        if nch > 1:
            base = tl.atomic_add(sync_ptr, nch - 1, sem="relaxed", scope="gpu")
            i = tl.arange(0, 64)
            om = i < nch - 1
            tl.atomic_xchg(
                ovl_ptr + 2 * (base + i),
                tl.full([64], 0, tl.int32) + e,
                mask=om,
                sem="relaxed",
                scope="gpu",
            )
            tl.atomic_xchg(
                ovl_ptr + 2 * (base + i) + 1, i + 1, mask=om, sem="relaxed", scope="gpu"
            )
        tl.debug_barrier()
        tl.atomic_add(sync_ptr + 1, 1, sem="release", scope="gpu")
    nv = tl.minimum(tl.maximum(c - ch * BM, 0), BM)
    j = tl.arange(0, BM)
    if c == c_tok:
        # Each token holds e at most once: compact over tokens in registers, [BM, M].
        kpos = tl.sum(tl.where(hit2, kcol[None, :], 0), 1)
        rank_m = tl.cumsum(has, 0) - has - ch * BM
        slot_m = mrow * TOPK_ + kpos
        slots = tl.sum(
            tl.where(
                (has[None, :] > 0) & (rank_m[None, :] == j[:, None]), slot_m[None, :], 0
            ),
            1,
        )
    else:
        # A row repeats an expert: compact the flat slots through a per-CTA L2 scratch.
        hi = tl.reshape(hi2, [NP])
        idx = tl.reshape(flat, [NP])
        rank = tl.cumsum(hi, 0) - hi - ch * BM
        sel = (hi > 0) & (rank >= 0) & (rank < BM)
        tl.atomic_xchg(scr_ptr + rank, idx, mask=sel, sem="relaxed", scope="gpu")
        tl.debug_barrier()
        slots = tl.load(scr_ptr + j, mask=j < nv, other=0, cache_modifier=".cg")
    return e, slots, nv, nch


@triton.jit
def _up_dec_kernel(
    x_ptr,  # bf16 x [M, K]
    w_ptr,  # w13 [E, 2*NI, K] (raw pointer, L2 prefetch only)
    b_desc,  # TMA desc on w13 [E, 2*NI, K], block [1, BN/2, BK]
    bs_ptr,  # w13_scale [E, 2*NI/128, K/128]
    act_ptr,  # ACT_Q: fp8 [numel, NI]; else fp32 [numel, NI]  (rows = flat slots)
    acts_ptr,  # ACT_Q: fp32 [numel, NI/128]
    ids_ptr,  # topk_ids [numel] int32
    cnt_ptr,  # int32 per virtual chunk: finished up tiles (release; empty chunks too), read by the down kernel
    tab_ptr,  # int32 [n virtual chunks, TW]: (slot count, expert, slots[BM]) for the down kernel
    sync_ptr,  # int32 [2]: work-list length, main CTAs registered
    ovl_ptr,  # int32 [2 * max overflow]: (expert, chunk) work list
    scr_ptr,  # int32 scratch, BM per CTA
    numel,
    nmain,  # main virtual chunks (E, or numel when FIRST_OCC)
    stride_bse,
    stride_bsn,
    stride_bsk,
    K: tl.constexpr,
    NI: tl.constexpr,
    TOPK_: tl.constexpr,
    TW: tl.constexpr,
    NP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FIRST_OCC: tl.constexpr,
    ACT_Q: tl.constexpr,
    QEPS: tl.constexpr,
    USE_GDC: tl.constexpr,
    SPIN_CAP: tl.constexpr,
    PF_K: tl.constexpr = 0,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    NT: tl.constexpr = (2 * NI) // BN
    pid_n = pid % NT
    v = pid // NT
    HALF0: tl.constexpr = BN // 2
    rr = tl.arange(0, BN)
    # Blocked w13: the tile's first K block is one contiguous 32 KB block (128 gate rows, then 128 up rows).
    pf_rows = w_ptr + (
        (pid_n * HALF0 // 128) * (K // 128) * 256 * 128
        + (pid_n * HALF0 % 128) * 128
        + tl.where(rr < HALF0, rr, 128 + rr - HALF0) * 128
    ).to(tl.int64)
    e, slots, nv, nch = _route_slots(
        ids_ptr,
        sync_ptr,
        ovl_ptr,
        scr_ptr + pid * BM,
        v,
        numel,
        nmain,
        (v < nmain) & (pid_n == 0),
        NP=NP,
        BM=BM,
        TOPK_=TOPK_,
        FIRST_OCC=FIRST_OCC,
        WAIT_REG=True,
        SPIN_CAP=SPIN_CAP,
        pf_ptr=pf_rows,
        pf_stride=2 * NI * K,
        PF_ROWS=BN,
        PF_K=PF_K,
    )
    if USE_GDC:
        # Trigger after routing, so a spinning down CTA never starves an up CTA of a slot
        # and every overflow chunk is registered before the down grid starts.
        tl.extra.cuda.gdc_launch_dependents()
    if pid_n == 0:
        tl.store(tab_ptr + v * TW, nv)
        tl.store(tab_ptr + v * TW + 1, e)
        tl.store(tab_ptr + v * TW + 2 + tl.arange(0, BM), slots)
    if nv == 0:
        tl.debug_barrier()
        tl.atomic_add(cnt_ptr + v, 1, sem="release", scope="gpu")
        return
    e64 = e.to(tl.int64)
    offs_s = slots.to(tl.int64)
    tmask = tl.arange(0, BM) < nv
    rows = offs_s // TOPK_
    offs_k = tl.arange(0, BK)

    HALF: tl.constexpr = (
        BN // 2
    )  # activation channels of this tile: gate rows [c0, c0+HALF), up rows NI + same
    c0 = pid_n * HALF
    sg_ptr = bs_ptr + e64 * stride_bse + (c0 // 128) * stride_bsn
    su_ptr = bs_ptr + e64 * stride_bse + ((NI + c0) // 128) * stride_bsn

    x_ptrs = x_ptr + rows[:, None] * K + offs_k[None, :]
    accg = tl.zeros((HALF, BM), dtype=tl.float32)
    accu = tl.zeros((HALF, BM), dtype=tl.float32)
    blk0 = (e * (NI // 128) + c0 // 128) * (K // 128)  # one 32 KB w13 block per K step
    for k in range(0, K, BK):
        xv = tl.load(x_ptrs, mask=tmask[:, None], other=0.0, cache_modifier=".cg").to(
            tl.float32
        )
        a, a_s = _quant_rows(xv, QEPS)
        b_gate = b_desc.load([blk0 + k // 128, c0 % 128, 0]).reshape(HALF, BK)
        b_up = b_desc.load([blk0 + k // 128, 128 + c0 % 128, 0]).reshape(HALF, BK)
        sg = tl.load(sg_ptr + (k // 128) * stride_bsk)
        su = tl.load(su_ptr + (k // 128) * stride_bsk)
        accg += tl.dot(b_gate, tl.trans(a)) * (sg * a_s[None, :])
        accu += tl.dot(b_up, tl.trans(a)) * (su * a_s[None, :])
        x_ptrs += BK

    g = tl.trans(accg)
    u = tl.trans(accu)
    act = g / (1.0 + tl.exp(-g)) * u
    offs_c = c0 + tl.arange(0, HALF)
    if ACT_Q:
        q, s = _quant_rows(act, QEPS)
        tl.store(
            act_ptr + offs_s[:, None] * NI + offs_c[None, :], q, mask=tmask[:, None]
        )
        tl.store(acts_ptr + offs_s * (NI // 128) + c0 // 128, s, mask=tmask)
    else:
        tl.store(
            act_ptr + offs_s[:, None] * NI + offs_c[None, :], act, mask=tmask[:, None]
        )
    tl.debug_barrier()
    tl.atomic_add(cnt_ptr + v, 1, sem="release", scope="gpu")


@triton.jit
def _down_dec_kernel(
    act_ptr,  # ACT_Q: fp8 [numel, K]; else fp32 [numel, K] (rows = flat slots)
    acts_ptr,  # ACT_Q: fp32 [numel, K/128]
    b_desc,  # TMA desc on w2 [E, N, K], block [1, BN, BK]
    bs_ptr,  # w2_scale [E, N/128, K/128]
    tw_ptr,  # topk_weights [numel] fp32
    cnt_ptr,  # int32 per virtual chunk: finished up tiles (release)
    tab_ptr,  # int32 [n virtual chunks, TW]: (slot count, expert, slots[BM]) written by the up kernel
    out_ptr,  # bf16 per-slot partials [numel, N] (rows = flat slots; each written by exactly one CTA)
    stride_bse,
    stride_bsn,
    stride_bsk,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK_: tl.constexpr,
    TW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ACT_Q: tl.constexpr,
    NUP: tl.constexpr,
    QEPS: tl.constexpr,
    USE_GDC: tl.constexpr,
    SPIN_CAP: tl.constexpr,
):
    pid = tl.program_id(0)
    NTN: tl.constexpr = N // BN
    pid_n = pid % NTN
    v = pid // NTN
    if USE_GDC:
        # Wait until the NUP up tiles of this virtual chunk (and its routing table row) are stored.
        _spin_ge(cnt_ptr + v, NUP, SPIN_CAP)
        tl.extra.cuda.gdc_launch_dependents()
    tw_i = tl.arange(0, TW)
    row = tl.load(tab_ptr + v * TW + tw_i, cache_modifier=".cg")
    nv = tl.sum(tl.where(tw_i == 0, row, 0), 0)
    if nv == 0:
        return
    e = tl.sum(tl.where(tw_i == 1, row, 0), 0)
    jj = tl.arange(0, BM)
    slots = tl.sum(tl.where(tw_i[None, :] == jj[:, None] + 2, row[None, :], 0), 1)

    e64 = e.to(tl.int64)
    offs_s = slots.to(tl.int64)
    tmask = tl.arange(0, BM) < nv
    offs_k = tl.arange(0, BK)
    w = tl.load(tw_ptr + offs_s, mask=tmask, other=0.0, cache_modifier=".cg")
    n0 = pid_n * BN
    offs_n = n0 + tl.arange(0, BN).to(tl.int64)
    bs_base = (
        bs_ptr + e64 * stride_bse + (n0 // 128) * stride_bsn
    )  # BN <= 128: one weight scale per K step
    a_ptrs = act_ptr + offs_s[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for k in range(0, K, BK):
        # .cg: other CTAs of a still-running grid wrote the activations; bypass L1.
        if ACT_Q:
            a = tl.load(a_ptrs, mask=tmask[:, None], other=0.0, cache_modifier=".cg")
            a_s = tl.load(
                acts_ptr + offs_s * (K // 128) + k // 128,
                mask=tmask,
                other=0.0,
                cache_modifier=".cg",
            )
        else:
            av = tl.load(a_ptrs, mask=tmask[:, None], other=0.0, cache_modifier=".cg")
            a, a_s = _quant_rows(av, QEPS)
        b = b_desc.load([e, n0, k]).reshape(BN, BK)
        bsc = tl.load(bs_base + (k // 128) * stride_bsk)
        acc += tl.dot(b, tl.trans(a)) * (bsc * a_s[None, :])
        a_ptrs += BK
    y = acc * w[None, :]
    # Per-slot partials, no atomics: the finalize kernel sums them in slot order.
    tl.store(
        out_ptr + offs_s[None, :] * N + offs_n[:, None],
        y.to(tl.bfloat16),
        mask=tmask[None, :],
    )


@triton.jit
def _finalize_dec_kernel(
    part_ptr,
    ids_ptr,
    out_ptr,
    cnt_ptr,
    M,
    N: tl.constexpr,
    TOPK_: tl.constexpr,
    NCNT: tl.constexpr,
    RB: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """out[m] = bf16(sum of part[m * TOPK + k] in slot order over slots with an expert); re-zeroes the counters."""
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    if tl.program_id(0) == 0 and tl.program_id(1) == 0:
        i = tl.arange(0, NCNT)
        tl.store(cnt_ptr + i, tl.zeros([NCNT], tl.int32))
    r = tl.program_id(0) * RB + tl.arange(0, RB)
    rm = r < M
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    s = tl.zeros([RB, BLOCK], tl.float32)
    for k in tl.static_range(TOPK_):
        # Loaded without waiting for the id; id -1 slots were not written this call and are dropped.
        sl = r.to(tl.int64) * TOPK_ + k
        ok = tl.load(ids_ptr + sl, mask=rm, other=-1) >= 0
        p = tl.load(
            part_ptr + sl[:, None] * N + cols[None, :],
            mask=rm[:, None],
            other=0.0,
            cache_modifier=".cg",
        )
        s += tl.where(ok[:, None], p.to(tl.float32), 0.0)
    tl.store(
        out_ptr + r[:, None] * N + cols[None, :], s.to(tl.bfloat16), mask=rm[:, None]
    )


@triton.jit
def _xquant_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    K: tl.constexpr,
    G: tl.constexpr,
    QEPS: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """One program per row: the row's K/128 groups as one [G, 128] tile (G = next pow2 of K/128, masked)."""
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    m = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, G)
    gm = g < K // 128
    cols = tl.arange(0, 128)
    ptr = m * K + g[:, None] * 128 + cols[None, :]
    v = tl.load(x_ptr + ptr, mask=gm[:, None], other=0.0).to(tl.float32)
    q, s = _quant_rows(v, QEPS)
    tl.store(q_ptr + ptr, q, mask=gm[:, None])
    tl.store(s_ptr + m * (K // 128) + g, s, mask=gm)


@triton.jit
def _up_kernel(
    xq_ptr,  # fp8 x [M, K]
    xs_ptr,  # fp32 x scales [M, K/128]
    b_desc,  # TMA desc on blocked w13 [E*NI/128*K/128, 256, 128], block [1, 128, 128]
    bs_ptr,  # w13_scale [E, 2*NI/128, K/128]
    act_ptr,  # fp8 [P, NI] (rows = sorted positions)
    acts_ptr,  # fp32 [P, NI/128]
    sorted_ptr,
    eid_ptr,
    ntp_ptr,
    bcnt_ptr,  # int32 per row block: finished up tiles (release), zeroed by the prefix kernel
    EM,
    num_valid,
    K: tl.constexpr,
    NI: tl.constexpr,
    TOPK_: tl.constexpr,
    BM: tl.constexpr,
    GROUP_M: tl.constexpr,
    QEPS: tl.constexpr,
    USE_GDC: tl.constexpr,
    SWAP: tl.constexpr,
):
    """BM sorted rows x (128 gate + 128 up channels); epilogue silu(g) * u quantized to fp8."""
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(EM, BM)
    num_pid_n: tl.constexpr = NI // 128
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    ntp = tl.load(ntp_ptr)
    if pid_m * BM >= ntp:
        return
    e = tl.load(eid_ptr + pid_m)
    if e < 0:
        return
    e64 = e.to(tl.int64)
    offs_tid = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_tok = tl.load(sorted_ptr + offs_tid).to(tl.int64)
    tmask = offs_tok < num_valid  # pad slots hold numel, so one compare masks them
    rows = offs_tok // TOPK_
    offs_k = tl.arange(0, 128)
    c0 = pid_n * 128
    sg_ptr = bs_ptr + e64 * (2 * NI // 128) * (K // 128) + (c0 // 128) * (K // 128)
    su_ptr = (
        bs_ptr + e64 * (2 * NI // 128) * (K // 128) + ((NI + c0) // 128) * (K // 128)
    )
    blk0 = (e * (NI // 128) + pid_n) * (K // 128)
    x_ptrs = xq_ptr + rows[:, None] * K + offs_k[None, :]
    if SWAP:
        accg = tl.zeros((128, BM), dtype=tl.float32)
        accu = tl.zeros((128, BM), dtype=tl.float32)
    else:
        accg = tl.zeros((BM, 128), dtype=tl.float32)
        accu = tl.zeros((BM, 128), dtype=tl.float32)
    for k in range(0, K, 128):
        a = tl.load(x_ptrs, mask=tmask[:, None], other=0.0)
        a_s = tl.load(xs_ptr + rows * (K // 128) + k // 128, mask=tmask, other=0.0)
        b_gate = b_desc.load([blk0 + k // 128, 0, 0]).reshape(128, 128)
        b_up = b_desc.load([blk0 + k // 128, 128, 0]).reshape(128, 128)
        sg = tl.load(sg_ptr + k // 128)
        su = tl.load(su_ptr + k // 128)
        if SWAP:
            accg += tl.dot(b_gate, tl.trans(a)) * (sg * a_s[None, :])
            accu += tl.dot(b_up, tl.trans(a)) * (su * a_s[None, :])
        else:
            accg += tl.dot(a, tl.trans(b_gate)) * (a_s[:, None] * sg)
            accu += tl.dot(a, tl.trans(b_up)) * (a_s[:, None] * su)
        x_ptrs += 128
    if SWAP:
        g = tl.trans(accg)
        u = tl.trans(accu)
    else:
        g = accg
        u = accu
    act = g / (1.0 + tl.exp(-g)) * u
    offs_c = c0 + tl.arange(0, 128)
    # Padding rows are stored too (as 0), so the down GEMM never reads unwritten rows.
    q, s = _quant_rows(act, QEPS)
    tl.store(act_ptr + offs_tid[:, None] * NI + offs_c[None, :], q)
    tl.store(acts_ptr + offs_tid * (NI // 128) + c0 // 128, s)
    tl.debug_barrier()
    tl.atomic_add(bcnt_ptr + pid_m, 1, sem="release", scope="gpu")


@triton.jit
def _down_kernel(
    acts_ptr,  # fp32 [P, K/128]
    a_desc,  # TMA desc on the fp8 act [P, K], block [BM, 128]
    b_desc,  # TMA desc on w2 [E, N, K], block [1, BN, 128]
    bs_ptr,  # w2_scale [E, N/128, K/128]
    tw_ptr,  # topk_weights [M*TOPK] fp32
    sorted_ptr,
    eid_ptr,
    ntp_ptr,
    bcnt_ptr,  # int32 per row block: finished up tiles
    out_ptr,  # bf16 per-slot rows [M*TOPK, N]
    EM,
    num_valid,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP_M: tl.constexpr,
    USE_GDC: tl.constexpr,
    SWAP: tl.constexpr,
    NUP: tl.constexpr,
    SPIN_CAP: tl.constexpr,
):
    """Sorted-row fp8 GEMM-down times the router weight into bf16 per-slot rows (summed by moe_sum_reduce).

    Under PDL a CTA waits only for the NUP up tiles of its own row block; the align outputs are complete because
    every up CTA passed its gdc_wait before this grid could launch.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(EM, BM)
    num_pid_n: tl.constexpr = N // BN
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    ntp = tl.load(ntp_ptr)
    if pid_m * BM >= ntp:
        return
    e = tl.load(eid_ptr + pid_m)
    if e < 0:
        # Slots routed to no expert (id -1) still reach moe_sum_reduce, so they get zero rows.
        offs_tok = tl.load(sorted_ptr + pid_m * BM + tl.arange(0, BM).to(tl.int64)).to(
            tl.int64
        )
        offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        tl.store(
            out_ptr + offs_tok[:, None] * N + offs_n[None, :],
            tl.zeros((BM, BN), dtype=tl.bfloat16),
            mask=(offs_tok < num_valid)[:, None],
        )
        return
    if USE_GDC:
        _spin_ge(bcnt_ptr + pid_m, NUP, SPIN_CAP)
        # Other CTAs wrote the activations through the generic proxy; the TMA loads below use the async proxy.
        tl.inline_asm_elementwise(
            "fence.proxy.async.global; // $0 $1",
            "=r,r",
            [pid_m],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    e64 = e.to(tl.int64)
    n0 = pid_n * BN
    offs_tid = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_tok = tl.load(sorted_ptr + offs_tid).to(tl.int64)
    tmask = offs_tok < num_valid
    offs_n = n0 + tl.arange(0, BN).to(tl.int64)
    bs_base = (
        bs_ptr + e64 * (N // 128) * (K // 128) + (n0 // 128) * (K // 128)
    )  # BN <= 128: one scale per K step
    if SWAP:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, 128):
        a = a_desc.load([pid_m * BM, k])
        a_s = tl.load(acts_ptr + offs_tid * (K // 128) + k // 128, cache_modifier=".cg")
        b = b_desc.load([e, n0, k]).reshape(BN, 128)
        bsc = tl.load(bs_base + k // 128)
        if SWAP:
            acc += tl.dot(b, tl.trans(a)) * (bsc * a_s[None, :])
        else:
            acc += tl.dot(a, tl.trans(b)) * (a_s[:, None] * bsc)
    w = tl.load(tw_ptr + offs_tok, mask=tmask, other=0.0)
    if SWAP:
        tl.store(
            out_ptr + offs_tok[None, :] * N + offs_n[:, None],
            (acc * w[None, :]).to(tl.bfloat16),
            mask=tmask[None, :],
        )
    else:
        tl.store(
            out_ptr + offs_tok[:, None] * N + offs_n[None, :],
            (acc * w[:, None]).to(tl.bfloat16),
            mask=tmask[:, None],
        )


@triton.jit
def _hist_kernel(
    ids_ptr,
    counts_ptr,
    numel,
    CH: tl.constexpr,
    NB: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0) * CH + tl.arange(0, CH)
    m = offs < numel
    b = tl.where(
        m, tl.load(ids_ptr + offs, mask=m, other=0) + 1, NB - 1
    )  # bucket 0 = id -1, NB-1 = unused
    h = tl.histogram(b, NB)
    bins = tl.arange(0, NB)
    tl.atomic_add(counts_ptr + bins, h, mask=(h > 0) & (bins < NB - 1), sem="relaxed")


@triton.jit
def _prefix_kernel(
    counts_ptr,
    start_ptr,
    cnt_ptr,
    cursor_ptr,
    ntp_ptr,
    bcnt_ptr,
    nblk,
    BM: tl.constexpr,
    NB: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    bins = tl.arange(0, NB)
    c = tl.load(counts_ptr + bins, cache_modifier=".cg")
    c = tl.where(bins < NB - 1, c, 0)
    pc = (c + BM - 1) // BM * BM
    excl = tl.cumsum(pc, 0) - pc
    tl.store(start_ptr + bins, excl)
    tl.store(cursor_ptr + bins, excl)
    tl.store(cnt_ptr + bins, c)
    tl.store(ntp_ptr, tl.sum(pc, 0))
    tl.store(counts_ptr + bins, tl.zeros_like(c))  # ready for the next call
    for j0 in range(0, nblk, 1024):  # this call's per-block up counters
        j = j0 + tl.arange(0, 1024)
        tl.store(bcnt_ptr + j, tl.zeros([1024], tl.int32), mask=j < nblk)


@triton.jit
def _scatter_fill_kernel(
    ids_ptr,
    sorted_ptr,
    eid_ptr,
    start_ptr,
    cnt_ptr,
    cursor_ptr,
    numel,
    nchunks,
    BM: tl.constexpr,
    CH: tl.constexpr,
    NB: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    if pid < nchunks:
        offs = pid * CH + tl.arange(0, CH)
        m = offs < numel
        bb = tl.load(ids_ptr + offs, mask=m, other=0) + 1
        pos = tl.atomic_add(
            cursor_ptr + bb, tl.full([CH], 1, tl.int32), mask=m, sem="relaxed"
        )
        tl.store(sorted_ptr + pos, offs, mask=m)
    else:
        bk = pid - nchunks
        st = tl.load(start_ptr + bk)
        c = tl.load(cnt_ptr + bk)
        padded = (c + BM - 1) // BM * BM
        nblk = padded // BM
        ev = tl.where(bk == 0, -1, bk - 1)
        for j0 in range(0, nblk, 128):
            j = j0 + tl.arange(0, 128)
            tl.store(
                eid_ptr + st // BM + j, tl.full([128], 0, tl.int32) + ev, mask=j < nblk
            )
        i = tl.arange(0, BM)
        tl.store(
            sorted_ptr + st + c + i,
            tl.full([BM], 0, tl.int32) + numel,
            mask=i < padded - c,
        )


_NVMAX = E + DECODE_MAX_M  # virtual chunks: main (<= E) + overflow (<= M)
_SCR = (
    _NVMAX * ((2 * INTER) // 128) * 16
)  # up scratch: BM ints per CTA of the widest up grid
_TW = 32  # routing table row: slot count, expert, BM slots (padded)
_NCNT = 1024
_SYNC_OFF = (
    _NCNT - 2
)  # cnt[_SYNC_OFF] = work-list length, cnt[_SYNC_OFF + 1] = main CTAs registered
_ALIGN_NB = 512
# Row blocks of the largest sorted-path call: 16-row blocks, E + 1 buckets each padded by < 16 rows.
_BCNT = SORTED_MAX_M * TOPK // 16 + E + 2
assert _NVMAX <= _SYNC_OFF


def prepare_buffers(device: torch.device) -> None:
    """Allocate the per-device persistent buffers (zeroed, about 3.4 MB); call before KV sizing and graph capture."""
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    key = ("bufs", device.index)
    if key in _CACHE:
        return
    z = dict(dtype=torch.int32, device=device)
    _CACHE[key] = dict(
        cnt=torch.zeros((_NCNT,), **z),
        scr=torch.zeros((_SCR,), **z),
        ovl=torch.zeros((2 * DECODE_MAX_M,), **z),
        part=torch.zeros(
            (DECODE_MAX_M * TOPK, HIDDEN), dtype=torch.bfloat16, device=device
        ),
        tab=torch.zeros((_NVMAX, _TW), **z),
        align=torch.zeros((4, _ALIGN_NB), **z),
        bcnt=torch.zeros((_BCNT,), **z),
    )


def _bufs(device: torch.device) -> dict:
    return _CACHE[("bufs", device.index)]


_DESCS: collections.OrderedDict[tuple, TensorDescriptor] = collections.OrderedDict()
_MAX_DESCS = 512


def _desc(t: torch.Tensor, block):
    # A captured graph keeps the descriptor bytes; the tensor itself is kept alive by its owner.
    key = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), tuple(block))
    d = _DESCS.get(key)
    if d is None:
        d = _DESCS[key] = TensorDescriptor(
            t, list(t.shape), list(t.stride()), list(block)
        )
        while len(_DESCS) > _MAX_DESCS:
            _DESCS.popitem(last=False)
    else:
        _DESCS.move_to_end(key)
    return d


# Expert-local view of w13 [2 * INTER, HIDDEN] as (half, group, row, kb, col) and the block layout as
# (group, kb, half, row, col).
_CKPT_VIEW = (2, INTER // 128, 128, HIDDEN // 128, 128)
_BLK_VIEW = (INTER // 128, HIDDEN // 128, 2, 128, 128)
_EXPERTS_PER_COPY = 8


def relayout_w13_(w13: torch.Tensor, experts=None) -> None:
    """Permute w13 [E, 2 * INTER, HIDDEN] in place into the block layout, a few experts at a time.

    Block (e * 4 + t) * 16 + kb holds the 128 gate rows then the 128 up rows of channel group t over K block kb,
    32 KB contiguous; the kernels read it through `blocked_view`. `experts`: a range of expert ids (default all).
    """
    r = range(w13.shape[0]) if experts is None else experts
    for e0 in range(r.start, r.stop, _EXPERTS_PER_COPY):
        e1 = min(e0 + _EXPERTS_PER_COPY, r.stop)
        src = w13[e0:e1].view(e1 - e0, *_CKPT_VIEW)
        w13[e0:e1].copy_(src.permute(0, 2, 4, 1, 3, 5).reshape(w13[e0:e1].shape))


def restore_w13_(w13: torch.Tensor, experts=None) -> None:
    """Inverse of `relayout_w13_`, in place: back to the checkpoint layout [E, 2 * INTER, HIDDEN]."""
    r = range(w13.shape[0]) if experts is None else experts
    for e0 in range(r.start, r.stop, _EXPERTS_PER_COPY):
        e1 = min(e0 + _EXPERTS_PER_COPY, r.stop)
        src = w13[e0:e1].view(e1 - e0, *_BLK_VIEW)
        w13[e0:e1].copy_(src.permute(0, 3, 1, 4, 2, 5).reshape(w13[e0:e1].shape))


def blocked_view(w13: torch.Tensor) -> torch.Tensor:
    return w13.view(E * (INTER // 128) * (HIDDEN // 128), 256, 128)


def _decode(x, topk_ids, topk_weights, w13b, s13, w2, s2, out):
    M = x.shape[0]
    device = x.device
    numel = M * TOPK
    cfg = _decode_cfg(M)
    BM = 16
    BN_UP = cfg["bn_up"]
    act_q = BN_UP == 256
    nt_up = (2 * INTER) // BN_UP
    BN_D = cfg["bn_d"]
    nt_dn = HIDDEN // BN_D
    # Main chunk-0 CTAs (per expert, or per flat slot when fewer) plus at most numel // BM overflow chunks.
    first_occ = numel <= 64
    nmain = numel if first_occ else E
    nv = nmain + numel // BM
    b = _bufs(device)
    cnt = b["cnt"]
    sync = cnt[_SYNC_OFF:]
    NP = triton.next_power_of_2(numel)
    act = torch.empty(
        (numel, INTER), dtype=FP8 if act_q else torch.float32, device=device
    )
    acts = (
        torch.empty((numel, INTER // GROUP), dtype=torch.float32, device=device)
        if act_q
        else act
    )
    _up_dec_kernel[(nv * nt_up,)](
        x,
        w13b,
        _desc(w13b, [1, BN_UP // 2, 128]),
        s13,
        act,
        acts,
        topk_ids,
        cnt,
        b["tab"],
        sync,
        b["ovl"],
        b["scr"],
        numel,
        nmain,
        s13.stride(0),
        s13.stride(1),
        s13.stride(2),
        K=HIDDEN,
        NI=INTER,
        TOPK_=TOPK,
        TW=_TW,
        NP=NP,
        BM=BM,
        BN=BN_UP,
        BK=128,
        FIRST_OCC=first_occ,
        ACT_Q=act_q,
        QEPS=QEPS,
        USE_GDC=True,
        SPIN_CAP=SPIN_CAP,
        launch_pdl=True,
        PF_K=128,
        num_warps=cfg["w_up"],
        num_stages=cfg["st_up"],
    )
    _down_dec_kernel[(nv * nt_dn,)](
        act,
        acts,
        _desc(w2, [1, BN_D, 128]),
        s2,
        topk_weights,
        cnt,
        b["tab"],
        b["part"],
        s2.stride(0),
        s2.stride(1),
        s2.stride(2),
        N=HIDDEN,
        K=INTER,
        TOPK_=TOPK,
        TW=_TW,
        BM=BM,
        BN=BN_D,
        BK=128,
        ACT_Q=act_q,
        NUP=nt_up,
        QEPS=QEPS,
        USE_GDC=True,
        SPIN_CAP=SPIN_CAP,
        launch_pdl=True,
        num_warps=cfg["w_d"],
        num_stages=cfg["st_d"],
    )
    RB, FB = 1, 256
    _finalize_dec_kernel[(triton.cdiv(M, RB), HIDDEN // FB)](
        b["part"],
        topk_ids,
        out,
        cnt,
        M,
        N=HIDDEN,
        TOPK_=TOPK,
        NCNT=_NCNT,
        RB=RB,
        BLOCK=FB,
        USE_GDC=True,
        launch_pdl=True,
        num_warps=4,
    )


def _own_align(topk_ids: torch.Tensor, BM: int):
    """moe_align with pad slots = numel; bucket 0 holds id -1 slots, and no output bit depends on in-bucket order."""
    device = topk_ids.device
    numel = topk_ids.numel()
    b = _bufs(device)
    counts, start, cnt, cursor = (
        b["align"][0],
        b["align"][1],
        b["align"][2],
        b["align"][3],
    )
    EM = triton.cdiv(numel + min(numel, E + 1) * (BM - 1), BM) * BM
    sorted_ids = torch.empty((EM,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((EM // BM,), dtype=torch.int32, device=device)
    ntp = torch.empty((1,), dtype=torch.int32, device=device)
    bcnt = b["bcnt"]
    CH = 4096
    nchunks = triton.cdiv(numel, CH)
    _hist_kernel[(nchunks,)](
        topk_ids,
        counts,
        numel,
        CH=CH,
        NB=_ALIGN_NB,
        USE_GDC=True,
        launch_pdl=True,
        num_warps=8,
    )
    _prefix_kernel[(1,)](
        counts,
        start,
        cnt,
        cursor,
        ntp,
        bcnt,
        EM // BM,
        BM=BM,
        NB=_ALIGN_NB,
        USE_GDC=True,
        launch_pdl=True,
        num_warps=8,
    )
    _scatter_fill_kernel[(nchunks + E + 1,)](
        topk_ids,
        sorted_ids,
        expert_ids,
        start,
        cnt,
        cursor,
        numel,
        nchunks,
        BM=BM,
        CH=CH,
        NB=_ALIGN_NB,
        USE_GDC=True,
        launch_pdl=True,
        num_warps=8,
    )
    return sorted_ids, expert_ids, ntp, bcnt


def _sorted_cfg(M: int) -> dict:
    # Measured on H200 (graph replay, L2 flushed): 64-row blocks win from 768 rows, 32-row blocks above 128.
    if M >= 768:  # x as the MMA A operand
        return dict(bm=64, swap=False, gm_up=16, w_up=8, st_up=4, gm_dn=64, st_dn=3)
    if M > 128:  # weights on the MMA M side
        return dict(bm=32, swap=True, gm_up=16, w_up=4, st_up=3, gm_dn=64, st_dn=3)
    return dict(bm=16, swap=True, gm_up=1, w_up=4, st_up=3, gm_dn=1, st_dn=3)


def _sorted_path(x, topk_ids, topk_weights, w13b, s13, w2, s2, out):
    from sgl_kernel import moe_sum_reduce

    M = x.shape[0]
    device = x.device
    numel = M * TOPK
    cfg = _sorted_cfg(M)
    BM = cfg["bm"]
    xq = torch.empty((M, HIDDEN), dtype=FP8, device=device)
    xs = torch.empty((M, HIDDEN // GROUP), dtype=torch.float32, device=device)
    _xquant_kernel[(M,)](
        x,
        xq,
        xs,
        K=HIDDEN,
        G=triton.next_power_of_2(HIDDEN // GROUP),
        QEPS=QEPS,
        USE_GDC=True,
        launch_pdl=True,
        num_warps=4,
    )
    sorted_ids, expert_ids, ntp, bcnt = _own_align(topk_ids, BM)
    EM = sorted_ids.shape[0]
    nblk = EM // BM
    act = torch.empty((EM, INTER), dtype=FP8, device=device)
    acts = torch.empty((EM, INTER // GROUP), dtype=torch.float32, device=device)
    _up_kernel[(nblk * (INTER // 128),)](
        xq,
        xs,
        _desc(w13b, [1, 128, 128]),
        s13,
        act,
        acts,
        sorted_ids,
        expert_ids,
        ntp,
        bcnt,
        EM,
        numel,
        K=HIDDEN,
        NI=INTER,
        TOPK_=TOPK,
        BM=BM,
        GROUP_M=cfg["gm_up"],
        QEPS=QEPS,
        USE_GDC=True,
        launch_pdl=True,
        SWAP=cfg["swap"],
        num_warps=cfg["w_up"],
        num_stages=cfg["st_up"],
    )
    BN_D = 128
    part = torch.empty((numel, HIDDEN), dtype=torch.bfloat16, device=device)
    a_desc = TensorDescriptor(act, list(act.shape), list(act.stride()), [BM, 128])
    _down_kernel[(nblk * (HIDDEN // BN_D),)](
        acts,
        a_desc,
        _desc(w2, [1, BN_D, 128]),
        s2,
        topk_weights,
        sorted_ids,
        expert_ids,
        ntp,
        bcnt,
        part,
        EM,
        numel,
        N=HIDDEN,
        K=INTER,
        BM=BM,
        BN=BN_D,
        GROUP_M=cfg["gm_dn"],
        USE_GDC=True,
        launch_pdl=True,
        SWAP=cfg["swap"],
        NUP=INTER // 128,
        SPIN_CAP=SPIN_CAP,
        num_warps=4,
        num_stages=cfg["st_dn"],
    )
    moe_sum_reduce(part.view(M, TOPK, HIDDEN), out, 1.0)


def routed_moe_fp8_sm90(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_blocked: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> torch.Tensor:
    """out[m] = sum_k topk_weights[m, k] * down(silu(gate) * up)(x[m]) for expert topk_ids[m, k].

    x [M, 2048] bf16, topk_ids [M, 8] int32, topk_weights [M, 8] fp32, w13_blocked [E * 64, 256, 128] fp8 from
    `blocked_view`, w13_scale [E, 8, 16], w2 [E, 2048, 512], w2_scale [E, 16, 4]; needs `prepare_buffers`.
    """
    M = x.shape[0]
    if topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
        raise ValueError("topk_ids must be int32 and topk_weights fp32")
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    if M <= DECODE_MAX_M:
        _decode(x, topk_ids, topk_weights, w13_blocked, w13_scale, w2, w2_scale, out)
        return out
    for r0 in range(0, M, SORTED_MAX_M):
        r1 = min(M, r0 + SORTED_MAX_M)
        _sorted_path(
            x[r0:r1],
            topk_ids[r0:r1],
            topk_weights[r0:r1],
            w13_blocked,
            w13_scale,
            w2,
            w2_scale,
            out[r0:r1],
        )
    return out

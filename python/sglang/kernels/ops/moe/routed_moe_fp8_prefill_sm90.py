"""Prefill path (M >= 1024 rows) of the SM90 fused routed experts: routed_moe_fp8_sm90's contract and w13 block layout.

Above LARGE_MIN_M rows: count/rank, route (x quantized once per token), the gathered JIT CUDA up GEMM, a DeepGEMM
down GEMM supplied by the caller, and a fixed-order combine. Up to LARGE_MIN_M: Triton up / down GEMMs on 64-row
blocks, then moe_sum_reduce. Outputs are run-to-run deterministic. Intermediates are allocated per call; the per-device
expert counters must be zero between calls, so one call at a time per device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

E, TOPK, HIDDEN, INTER = 256, 8, 2048, 512
GROUP = 128
# DeepGEMM SM90 m-grouped contiguous layout alignment (its BLOCK_M).
ALIGN_M = 128
FP8 = torch.float8_e4m3fn
QEPS = 1e-10
# Slots per program of the count/rank kernel; measured best of 128..2048 on H200.
RANK_CS = 512
# Measured on H200: the gathered CUDA up + DeepGEMM down path wins above 4096 rows
# (at 4096 the Triton path takes 484 us vs 528 us).
LARGE_MIN_M = 4096
# Rows per kernel call (the default chunked prefill size); larger calls run in chunks of MAX_M rows.
MAX_M = 8192

_CACHE: Dict[tuple, object] = {}


@triton.jit
def _quant_last(v, QEPS: tl.constexpr):
    """fp32 [R, G, 128] (128-groups on the last axis) -> (fp8 codes, fp32 dequant scale [R, G])."""
    a = tl.maximum(tl.max(tl.abs(v), axis=2), QEPS)
    inv = tl.math.div_rn(tl.full(a.shape, 1.0, tl.float32), a) * 448.0
    q = v * inv[:, :, None]
    q = tl.minimum(tl.maximum(q, -448.0), 448.0).to(tl.float8e4nv)
    return q, a * (1.0 / 448.0)


@triton.jit
def _count_rank_kernel(
    ids_ptr,
    cnt_ptr,
    scr_ptr,
    rank_ptr,
    start_ptr,
    numel,
    NE: tl.constexpr,
    CS: tl.constexpr,
    NB: tl.constexpr,
    ALIGN: tl.constexpr,
):
    """rank[slot] = the slot's row in its expert's segment, with one atomic per (chunk of CS slots, expert).

    The last program (ticket at cnt[NE]) writes segment starts (counts padded to ALIGN) | counts | total rows |
    block-list positions, and re-zeroes the counters.
    """
    pid = tl.program_id(0)
    loc = tl.arange(0, CS)
    offs = pid * CS + loc
    m = offs < numel
    e = tl.load(ids_ptr + offs, mask=m, other=-1)
    ok = m & (e >= 0) & (e < NE)
    eb = tl.where(ok, e, NE)  # bucket NE: id -1 (padded graph row) / out of range
    h = tl.histogram(eb, NB)
    bins = tl.arange(0, NB)
    base = tl.atomic_add(cnt_ptr + bins, h, mask=(bins < NE) & (h > 0), sem="relaxed")
    # rank of the j-th slot in (expert, position) order = base[e] + j - (first sorted index of e in the chunk)
    tl.store(scr_ptr + pid * NB + bins, base - (tl.cumsum(h, 0) - h))
    srt = tl.sort(eb * CS + loc)
    es = srt // CS
    src = srt % CS
    tl.debug_barrier()
    o = tl.load(scr_ptr + pid * NB + es)
    tl.store(
        rank_ptr + pid * CS + src, o + loc, mask=(es < NE) & (pid * CS + src < numel)
    )
    # ticket (threadFenceReduction pattern): fence the counter atomics, CTA barrier, then the ticket
    tl.inline_asm_elementwise(
        "fence.acq_rel.gpu; mov.b32 $0, $1;",
        "=r,r",
        [base],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.debug_barrier()
    ticket = tl.atomic_add(cnt_ptr + NE, 1, sem="acq_rel")
    if ticket == tl.num_programs(0) - 1:
        ex = tl.arange(0, NE)
        c = tl.atomic_add(
            cnt_ptr + ex, tl.zeros([NE], tl.int32), sem="acquire"
        )  # coherent read of the totals
        pc = (c + ALIGN - 1) // ALIGN * ALIGN
        tl.store(start_ptr + ex, tl.cumsum(pc, 0) - pc)
        tl.store(start_ptr + NE + ex, c)
        tl.store(start_ptr + 2 * NE, tl.sum(pc, 0))
        # Up block order: experts in id order (weights stay in L2), single-block experts with <= ALIGN/2 rows last,
        # so the cheapest items fill the persistent kernel's partial final round.
        nb = pc // ALIGN
        tiny = ((c > 0) & (c <= ALIGN // 2)).to(tl.int32)
        nbig = nb * (1 - tiny)
        tl.store(
            start_ptr + 2 * NE + 1 + ex,
            tl.where(
                tiny > 0,
                tl.sum(nbig, 0) + tl.cumsum(tiny, 0) - tiny,
                tl.cumsum(nbig, 0) - nbig,
            ),
        )
        tl.store(cnt_ptr + ex, tl.zeros_like(c))  # ready for the next call
        tl.store(cnt_ptr + NE, 0)


@triton.jit
def _route_kernel(
    x_ptr,
    ids_ptr,
    rank_ptr,
    start_ptr,
    xq_ptr,
    xs_ptr,
    pos_ptr,
    rtok_ptr,
    midx_ptr,
    blist_ptr,
    M,
    EM,
    ntok_prog,
    K: tl.constexpr,
    TOPK_: tl.constexpr,
    NE: tl.constexpr,
    BT: tl.constexpr,
    ALIGN: tl.constexpr,
    FILL: tl.constexpr,
    QEPS: tl.constexpr,
):
    """Programs [0, ntok_prog): quantize x once per token and place each slot (pos[slot], row_tok[row]).

    Programs [ntok_prog, +NE): per-row expert ids (-1 on padding) and the up block list; then -1 on rows [total, EM)
    and the zero row M of xq / xs that the up kernel reads for padding rows.
    """
    pid = tl.program_id(0)
    G: tl.constexpr = K // 128
    if pid < ntok_prog:
        t = pid * BT + tl.arange(0, BT)
        tm = t < M
        t64 = t.to(tl.int64)
        kk = tl.arange(0, TOPK_)
        sl = t64[:, None] * TOPK_ + kk[None, :]
        e = tl.load(ids_ptr + sl, mask=tm[:, None], other=-1)
        ok = tm[:, None] & (e >= 0) & (e < NE)
        p = tl.load(start_ptr + e, mask=ok, other=0) + tl.load(
            rank_ptr + sl, mask=ok, other=0
        )
        p = tl.where(ok, p, -1)
        tl.store(pos_ptr + sl, p, mask=tm[:, None])
        tl.store(rtok_ptr + p, tl.broadcast_to(t[:, None], (BT, TOPK_)), mask=ok)
        g = tl.arange(0, G)
        c = tl.arange(0, 128)
        off = g[None, :, None] * 128 + c[None, None, :]
        v = tl.load(
            x_ptr + t64[:, None, None] * K + off, mask=tm[:, None, None], other=0.0
        ).to(tl.float32)
        q, s = _quant_last(v, QEPS)
        tl.store(xq_ptr + t64[:, None, None] * K + off, q, mask=tm[:, None, None])
        tl.store(xs_ptr + t64[:, None] * G + g[None, :], s, mask=tm[:, None])
    else:
        f = pid - ntok_prog
        if f < NE:
            st = tl.load(start_ptr + f)
            cn = tl.load(start_ptr + NE + f)
            pc = (cn + ALIGN - 1) // ALIGN * ALIGN
            for r0 in range(0, pc, FILL):
                r = r0 + tl.arange(0, FILL)
                tl.store(midx_ptr + st + r, tl.where(r < cn, f, -1), mask=r < pc)
                tl.store(
                    rtok_ptr + st + r,
                    tl.full([FILL], -1, tl.int32),
                    mask=(r >= cn) & (r < pc),
                )
            nb = pc // ALIGN
            fs = tl.load(start_ptr + 2 * NE + 1 + f)
            for b0 in range(0, nb, 64):
                bi = b0 + tl.arange(0, 64)
                tl.store(blist_ptr + fs + bi, st // ALIGN + bi, mask=bi < nb)
        else:
            tot = tl.load(start_ptr + 2 * NE)
            r = (f - NE) * FILL + tl.arange(0, FILL)
            tl.store(
                midx_ptr + r, tl.full([FILL], -1, tl.int32), mask=(r >= tot) & (r < EM)
            )
            if f == NE:
                m64 = M.to(tl.int64)
                tl.store(
                    xq_ptr + m64 * K + tl.arange(0, K), tl.zeros([K], tl.float8e4nv)
                )
                tl.store(xs_ptr + m64 * G + tl.arange(0, G), tl.zeros([G], tl.float32))


@triton.jit
def _combine_kernel(
    y_ptr,
    pos_ptr,
    tw_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    TOPK_: tl.constexpr,
    TB: tl.constexpr,
    BN: tl.constexpr,
):
    t = tl.program_id(0) * TB + tl.arange(0, TB)
    tm = t < M
    t64 = t.to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((TB, BN), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        p = tl.load(pos_ptr + t64 * TOPK_ + k, mask=tm, other=-1)
        w = tl.load(tw_ptr + t64 * TOPK_ + k, mask=tm, other=0.0)
        ok = p >= 0
        y = tl.load(
            y_ptr + p.to(tl.int64)[:, None] * N + n[None, :],
            mask=ok[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        acc += tl.where(ok, w, 0.0)[:, None] * y.to(tl.float32)
    tl.store(
        out_ptr + t64[:, None] * N + n[None, :], acc.to(tl.bfloat16), mask=tm[:, None]
    )


# ===== Triton path, 1024 <= M <= LARGE_MIN_M =====


@triton.jit
def _h_quant_rows(v, QEPS: tl.constexpr):
    """fp32 [R, 128] -> (fp8 [R, 128], fp32 dequant scale [R])."""
    a = tl.maximum(tl.max(tl.abs(v), axis=1), QEPS)
    inv = tl.math.div_rn(tl.full(a.shape, 1.0, tl.float32), a) * 448.0
    q = v * inv[:, None]
    q = tl.minimum(tl.maximum(q, -448.0), 448.0).to(tl.float8e4nv)
    return q, a * (1.0 / 448.0)


@triton.jit
def _h_up_kernel(
    x_ptr,  # fp8 x [M, K]
    xs_ptr,  # fp32 x scales [M, K/128]
    b_desc,  # TMA desc on block-layout w13 [E*64, 256, 128], block [1, BN/2, BK]
    bs_ptr,  # w13_scale [E, 2*NI/128, K/128]
    act_ptr,  # fp8 [P, NI] (rows = sorted positions)
    acts_ptr,  # fp32 [P, NI/128]
    sorted_ptr,
    eid_ptr,
    ntp_ptr,
    EM,
    num_valid,
    stride_bse,
    stride_bsn,
    stride_bsk,
    K: tl.constexpr,
    NI: tl.constexpr,
    TOPK_: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    QEPS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(EM, BM)
    num_pid_n: tl.constexpr = (2 * NI) // BN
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
    tmask = offs_tok < num_valid
    rows = offs_tok // TOPK_
    offs_k = tl.arange(0, BK)

    HALF: tl.constexpr = (
        BN // 2
    )  # activation channels of this tile: gate rows [c0, c0+HALF), up rows NI + same
    c0 = pid_n * HALF
    sg_ptr = bs_ptr + e64 * stride_bse + (c0 // 128) * stride_bsn
    su_ptr = bs_ptr + e64 * stride_bse + ((NI + c0) // 128) * stride_bsn

    x_ptrs = x_ptr + rows[:, None] * K + offs_k[None, :]
    accg = tl.zeros((BM, HALF), dtype=tl.float32)
    accu = tl.zeros((BM, HALF), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=tmask[:, None], other=0.0)
        a_s = tl.load(xs_ptr + rows * (K // 128) + k // 128, mask=tmask, other=0.0)
        # block (e*4 + c0/128)*16 + k/128 of the block layout: gate rows 0..127, up rows 128..255
        blk = (e * (NI // 128) + c0 // 128) * (K // 128) + k // 128
        b_gate = b_desc.load([blk, 0, 0]).reshape(HALF, BK)
        b_up = b_desc.load([blk, 128, 0]).reshape(HALF, BK)
        sg = tl.load(sg_ptr + (k // 128) * stride_bsk)
        su = tl.load(su_ptr + (k // 128) * stride_bsk)
        accg += tl.dot(a, tl.trans(b_gate)) * (a_s[:, None] * sg)
        accu += tl.dot(a, tl.trans(b_up)) * (a_s[:, None] * su)
        x_ptrs += BK

    act = accg / (1.0 + tl.exp(-accg)) * accu
    offs_c = c0 + tl.arange(0, HALF)
    # Rows of padding slots are stored too (x masked to 0 -> act 0), so the down GEMM never reads unwritten rows.
    q, s = _h_quant_rows(act, QEPS)
    tl.store(act_ptr + offs_tid[:, None] * NI + offs_c[None, :], q)
    tl.store(acts_ptr + offs_tid * (NI // 128) + c0 // 128, s)


@triton.jit
def _h_down_kernel(
    acts_ptr,  # fp32 [P, K/128]
    a_desc,  # TMA desc on the fp8 act [P, K] (sorted rows), block [BM, BK]
    b_desc,  # TMA desc on w2 [E, N, K], block [1, BN, BK]
    bs_ptr,  # w2_scale [E, N/128, K/128]
    tw_ptr,  # topk_weights [M*TOPK] fp32
    sorted_ptr,
    eid_ptr,
    ntp_ptr,
    out_ptr,  # bf16 per-slot rows [M*TOPK, N]
    EM,
    num_valid,
    stride_bse,
    stride_bsn,
    stride_bsk,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK_: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(EM, BM)
    num_pid_n: tl.constexpr = N // BN
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # sorted / expert ids come from the align kernel, which completed before the up kernel passed its gdc_wait.
    ntp = tl.load(ntp_ptr)
    if pid_m * BM >= ntp:
        return
    e = tl.load(eid_ptr + pid_m)
    if e < 0:
        return

    e64 = e.to(tl.int64)
    n0 = pid_n * BN
    offs_tid = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_tok = tl.load(sorted_ptr + offs_tid).to(tl.int64)
    tmask = offs_tok < num_valid
    offs_n = n0 + tl.arange(0, BN).to(tl.int64)
    bs_base = (
        bs_ptr + e64 * stride_bse + (n0 // 128) * stride_bsn
    )  # BN <= 128: one weight scale block per K step

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = a_desc.load([pid_m * BM, k])
        # .cg: written by the up kernel through L2
        a_s = tl.load(acts_ptr + offs_tid * (K // 128) + k // 128, cache_modifier=".cg")
        b = b_desc.load([e, n0, k]).reshape(BN, BK)
        bsc = tl.load(bs_base + (k // 128) * stride_bsk)
        acc += tl.dot(a, tl.trans(b)) * (a_s[:, None] * bsc)

    w = tl.load(tw_ptr + offs_tok, mask=tmask, other=0.0)
    tl.store(
        out_ptr + offs_tok[:, None] * N + offs_n[None, :],
        (acc * w[:, None]).to(tl.bfloat16),
        mask=tmask[:, None],
    )


@triton.jit
def _rank_xq_kernel(
    ids_ptr,
    cnt_ptr,
    scr_ptr,
    rank_ptr,
    x_ptr,
    xq_ptr,
    xs_ptr,
    numel,
    M,
    nchunks,
    NE: tl.constexpr,
    NB: tl.constexpr,
    CS: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    QEPS: tl.constexpr,
):
    """Programs [0, nchunks): rank[slot] within its expert by a per-chunk counting sort; cnt[e] ends as the count.

    Programs [nchunks, ...): x quantized once per token.
    """
    pid = tl.program_id(0)
    if pid < nchunks:
        loc = tl.arange(0, CS)
        offs = pid * CS + loc
        m = offs < numel
        e = tl.load(ids_ptr + offs, mask=m, other=-1)
        ok = m & (e >= 0) & (e < NE)
        eb = tl.where(ok, e, NE)  # bucket NE: id -1 (padded graph row) / out of range
        h = tl.histogram(eb, NB)
        bins = tl.arange(0, NB)
        base = tl.atomic_add(
            cnt_ptr + bins, h, mask=(bins < NE) & (h > 0), sem="relaxed"
        )
        # rank of the j-th slot in (expert, position) order = base[e] + j - (first sorted index of e in the chunk)
        tl.store(scr_ptr + pid * NB + bins, base - (tl.cumsum(h, 0) - h))
        srt = tl.sort(eb * CS + loc)
        es = srt // CS
        src = srt % CS
        tl.debug_barrier()
        o = tl.load(scr_ptr + pid * NB + es)
        tl.store(
            rank_ptr + pid * CS + src,
            o + loc,
            mask=(es < NE) & (pid * CS + src < numel),
        )
    else:
        t = (pid - nchunks) * BT + tl.arange(0, BT)
        tm = t < M
        t64 = t.to(tl.int64)
        G: tl.constexpr = K // 128
        g = tl.arange(0, G)
        c = tl.arange(0, 128)
        off = g[None, :, None] * 128 + c[None, None, :]  # [1, G, 128]
        v = tl.load(
            x_ptr + t64[:, None, None] * K + off, mask=tm[:, None, None], other=0.0
        ).to(tl.float32)
        q, sc = _quant_last(v, QEPS)  # [BT, G, 128], [BT, G]
        tl.store(xq_ptr + t64[:, None, None] * K + off, q, mask=tm[:, None, None])
        tl.store(xs_ptr + t64[:, None] * G + g[None, :], sc, mask=tm[:, None])


@triton.jit
def _prefix_bm_kernel(cnt_ptr, start_ptr, ntp_ptr, NE: tl.constexpr, BM: tl.constexpr):
    """One program: per-expert segment starts (counts padded to BM rows) | counts, total padded rows; zero cnt."""
    bins = tl.arange(0, NE)
    c = tl.load(cnt_ptr + bins, cache_modifier=".cg")
    pc = (c + BM - 1) // BM * BM
    tl.store(start_ptr + bins, tl.cumsum(pc, 0) - pc)
    tl.store(start_ptr + NE + bins, c)
    tl.store(ntp_ptr, tl.sum(pc, 0))
    tl.store(cnt_ptr + bins, tl.zeros_like(c))


@triton.jit
def _place_kernel(
    ids_ptr,
    rank_ptr,
    start_ptr,
    sorted_ptr,
    eid_ptr,
    part_ptr,
    numel,
    nchunks,
    NE: tl.constexpr,
    CS: tl.constexpr,
    BM: tl.constexpr,
    FILL: tl.constexpr,
    N: tl.constexpr,
):
    """moe_align_block_size's layout: programs [0, nchunks) place slots and zero id -1 per-slot rows;

    programs [nchunks, +NE) fill each expert's padding with numel and its blocks' expert id.
    """
    pid = tl.program_id(0)
    if pid < nchunks:
        offs = pid * CS + tl.arange(0, CS)
        m = offs < numel
        e = tl.load(ids_ptr + offs, mask=m, other=-1)
        ok = m & (e >= 0) & (e < NE)
        p = tl.load(start_ptr + e, mask=ok, other=0) + tl.load(
            rank_ptr + offs, mask=ok, other=0
        )
        tl.store(sorted_ptr + p, offs, mask=ok)
        # A slot with no expert is never placed, but moe_sum_reduce still reads its per-slot row.
        none = m & ~ok
        if tl.max(none.to(tl.int32), 0) > 0:
            for c0 in range(0, N, 256):
                c = c0 + tl.arange(0, 256)
                tl.store(
                    part_ptr + offs.to(tl.int64)[:, None] * N + c[None, :],
                    tl.zeros((CS, 256), dtype=tl.bfloat16),
                    mask=none[:, None],
                )
    else:
        f = pid - nchunks
        st = tl.load(start_ptr + f)
        cn = tl.load(start_ptr + NE + f)
        pc = (cn + BM - 1) // BM * BM
        i = tl.arange(0, BM)
        tl.store(
            sorted_ptr + st + cn + i,
            tl.full([BM], 0, tl.int32) + numel,
            mask=i < pc - cn,
        )
        for j0 in range(0, pc // BM, FILL):
            j = j0 + tl.arange(0, FILL)
            tl.store(
                eid_ptr + st // BM + j,
                tl.full([FILL], 0, tl.int32) + f,
                mask=j < pc // BM,
            )


@cache_once
def _jit_up_module() -> Module:
    return load_jit(
        "routed_moe_fp8_up_sm90",
        cuda_files=["moe/routed_moe_fp8_up_sm90.cuh"],
        cuda_wrappers=[("up_gemm", "routed_moe_fp8_up_sm90_gemm")],
        cuda_arch_policy="specific",
    )


def _em(M: int, align: int) -> int:
    """Row capacity of the expert-sorted layout for M tokens: any routing fits (each expert pads < align rows)."""
    numel = M * TOPK
    return triton.cdiv(numel + min(numel, E) * (align - 1), align) * align


def prepare_workspace(device: torch.device) -> None:
    """Allocate the per-device zeroed expert counters and build the up kernel; call before graph capture."""
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    key = ("ws", device.index)
    if key not in _CACHE:
        z = dict(dtype=torch.int32, device=device)
        _CACHE[key] = dict(
            cnt=torch.zeros((E + 1,), **z),  # large path: expert counters | ticket
            # segment starts | counts | total rows | block-list positions
            start=torch.zeros((3 * E + 1,), **z),
            s_cnt=torch.zeros((E,), **z),  # small path: expert counters
            s_start=torch.zeros((2 * E,), **z),
            ntp=torch.zeros((1,), **z),
        )
        _CACHE[("nsm", device.index)] = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
    _jit_up_module()


def _h_desc(t, block):
    # Weights only: the cached descriptor keeps its tensor alive.
    key = ("hdesc", t.data_ptr(), tuple(t.shape), tuple(t.stride()), tuple(block))
    d = _CACHE.get(key)
    if d is None:
        d = _CACHE[key] = TensorDescriptor(
            t, list(t.shape), list(t.stride()), list(block)
        )
    return d


def _small(x, topk_ids, topk_weights, w13b, s13, w2, s2, out):
    from sgl_kernel import moe_sum_reduce

    M = x.shape[0]
    device = x.device
    ws = _CACHE[("ws", device.index)]
    numel = M * TOPK
    BM, CS, NB, BT = 64, 1024, 512, 4
    # Measured on H200: 2 stages are ~23% slower at 4096 rows.
    UP_STAGES, UP_WARPS, GM_UP, GM_DN, DN_STAGES = 4, 8, 1, 32, 3
    nchunks = triton.cdiv(numel, CS)
    EM = _em(M, BM)
    i32 = dict(dtype=torch.int32, device=device)
    f32 = dict(dtype=torch.float32, device=device)
    cnt, start, ntp = ws["s_cnt"], ws["s_start"], ws["ntp"]
    # Largest first, as in _large.
    part = torch.empty((numel, HIDDEN), dtype=torch.bfloat16, device=device)
    act = torch.empty((EM, INTER), dtype=FP8, device=device)
    xq = torch.empty((M, HIDDEN), dtype=FP8, device=device)
    acts = torch.empty((EM, INTER // GROUP), **f32)
    xs = torch.empty((M, HIDDEN // GROUP), **f32)
    scr = torch.empty((nchunks, NB), **i32)
    rank = torch.empty((numel,), **i32)
    sorted_ids = torch.empty((EM,), **i32)
    expert_ids = torch.empty((EM // BM,), **i32)
    _rank_xq_kernel[(nchunks + triton.cdiv(M, BT),)](
        topk_ids,
        cnt,
        scr,
        rank,
        x,
        xq,
        xs,
        numel,
        M,
        nchunks,
        NE=E,
        NB=NB,
        CS=CS,
        K=HIDDEN,
        BT=BT,
        QEPS=QEPS,
        num_warps=4,
    )
    _prefix_bm_kernel[(1,)](cnt, start, ntp, NE=E, BM=BM, num_warps=4)
    _place_kernel[(nchunks + E,)](
        topk_ids,
        rank,
        start,
        sorted_ids,
        expert_ids,
        part,
        numel,
        nchunks,
        NE=E,
        CS=CS,
        BM=BM,
        FILL=128,
        N=HIDDEN,
        num_warps=4,
    )
    nblk = EM // BM
    BN_UP = 256
    _h_up_kernel[(nblk * ((2 * INTER) // BN_UP),)](
        xq,
        xs,
        _h_desc(w13b, [1, BN_UP // 2, 128]),
        s13,
        act,
        acts,
        sorted_ids,
        expert_ids,
        ntp,
        EM,
        numel,
        s13.stride(0),
        s13.stride(1),
        s13.stride(2),
        K=HIDDEN,
        NI=INTER,
        TOPK_=TOPK,
        BM=BM,
        BN=BN_UP,
        BK=128,
        GROUP_M=GM_UP,
        QEPS=QEPS,
        num_warps=UP_WARPS,
        num_stages=UP_STAGES,
    )
    BN_D = 128
    _h_down_kernel[(nblk * (HIDDEN // BN_D),)](
        acts,
        TensorDescriptor(act, list(act.shape), list(act.stride()), [BM, 128]),
        _h_desc(w2, [1, BN_D, 128]),
        s2,
        topk_weights,
        sorted_ids,
        expert_ids,
        ntp,
        part,
        EM,
        numel,
        s2.stride(0),
        s2.stride(1),
        s2.stride(2),
        N=HIDDEN,
        K=INTER,
        TOPK_=TOPK,
        BM=BM,
        BN=BN_D,
        BK=128,
        GROUP_M=GM_DN,
        num_warps=4,
        num_stages=DN_STAGES,
    )
    moe_sum_reduce(part.view(M, TOPK, HIDDEN), out, 1.0)


def _large(x, topk_ids, topk_weights, w13b, s13, w2, s2, out, down_gemm):
    M = x.shape[0]
    device = x.device
    ws = _CACHE[("ws", device.index)]
    EM = _em(M, ALIGN_M)
    numel = M * TOPK
    i32 = dict(dtype=torch.int32, device=device)
    f32 = dict(dtype=torch.float32, device=device)
    cnt, start = ws["cnt"], ws["start"]
    # Largest first: measured on Qwen3.6, the prefill CUDA-graph pool grows 0.33 GB less than with small first.
    d2 = torch.empty((EM, HIDDEN), dtype=torch.bfloat16, device=device)
    a2 = torch.empty((EM, INTER), dtype=FP8, device=device)
    # Row M: the zero row the up kernel reads for padding rows (written by the route kernel).
    xq = torch.empty((M + 1, HIDDEN), dtype=FP8, device=device)
    a2s_t = torch.empty((INTER // GROUP, EM), **f32)  # MN-major scales
    xs = torch.empty((M + 1, HIDDEN // GROUP), **f32)
    scr = torch.empty((triton.cdiv(numel, RANK_CS), 512), **i32)
    rank = torch.empty((numel,), **i32)
    pos = torch.empty((numel,), **i32)
    blist = torch.empty((EM // ALIGN_M,), **i32)
    midx = torch.empty((EM,), **i32)
    rtok = torch.empty((EM,), **i32)
    _count_rank_kernel[(triton.cdiv(numel, RANK_CS),)](
        topk_ids,
        cnt,
        scr,
        rank,
        start,
        numel,
        NE=E,
        CS=RANK_CS,
        NB=512,
        ALIGN=ALIGN_M,
        num_warps=4,
    )
    BT, FILL = 2, 1024
    ntok = triton.cdiv(M, BT)
    _route_kernel[(ntok + E + triton.cdiv(EM, FILL),)](
        x,
        topk_ids,
        rank,
        start,
        xq,
        xs,
        pos,
        rtok,
        midx,
        blist,
        M,
        EM,
        ntok,
        K=HIDDEN,
        TOPK_=TOPK,
        NE=E,
        BT=BT,
        ALIGN=ALIGN_M,
        FILL=FILL,
        QEPS=QEPS,
        num_warps=4,
    )
    _jit_up_module().up_gemm(
        xq,
        xs,
        rtok,
        midx,
        start[2 * E :],
        blist,
        w13b,
        s13,
        a2,
        a2s_t,
        _CACHE[("nsm", device.index)],
    )
    down_gemm(a2=a2, a2_scale=a2s_t.t(), w2=w2, w2_scale=s2, out=d2, m_indices=midx)
    TB, BN = 4, 1024
    _combine_kernel[(triton.cdiv(M, TB), HIDDEN // BN)](
        d2, pos, topk_weights, out, M, N=HIDDEN, TOPK_=TOPK, TB=TB, BN=BN, num_warps=4
    )


DownGemm = Callable[..., None]


def routed_moe_fp8_prefill_sm90(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_blocked: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    down_gemm: DownGemm,
) -> torch.Tensor:
    """routed_moe_fp8_sm90's contract for M >= 1024 rows; needs `prepare_workspace`.

    `down_gemm(a2=, a2_scale=, w2=, w2_scale=, out=, m_indices=)`: DeepGEMM's m-grouped contiguous FP8 GEMM,
    out[r] = a2[r] @ w2[m_indices[r]]^T for m_indices[r] >= 0, MN-major scales, 128-row expert segments.
    """
    M = x.shape[0]
    if topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
        raise ValueError("topk_ids must be int32 and topk_weights fp32")
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    for r0 in range(0, M, MAX_M):
        r1 = min(M, r0 + MAX_M)
        args = (
            x[r0:r1],
            topk_ids[r0:r1],
            topk_weights[r0:r1],
            w13_blocked,
            w13_scale,
            w2,
            w2_scale,
            out[r0:r1],
        )
        if r1 - r0 > LARGE_MIN_M:
            _large(*args, down_gemm)
        else:
            _small(*args)
    return out

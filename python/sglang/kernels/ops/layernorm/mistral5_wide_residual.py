"""Mistral 5 Flash 3-stream bf16 wide-residual boundary on SM90: the write that ends one branch, fused with the
read(s) and RMSNorm(s) that start the next, as one Gluon launch.

    wide_residual_group(streams, update, update2, retention, write_factors, read_factors, norm_weights, eps,
                        streams_out=None) -> (new_streams, [normed_0, (normed_1)])

    streams        [T, 3 * 5632] bf16 contiguous; stream k = columns [k*5632, (k+1)*5632)
    update         [T, 5632] bf16, or None for a boundary without a write (return `streams` itself as new_streams)
    update2        [T, 5632] bf16 or None; the MoE write uses U = bf16(update2 + update)
    retention      3 bf16 (any contiguous shape) or None; new stream k = bf16(bf16(X_k * retention_k) + U * write_k)
    write_factors  3 bf16 (any contiguous shape) or None
    read_factors   list of 1 or 2 tensors of 3 bf16; read_j = bf16((f0*Y_0 + f1*Y_1) + f2*Y_2) in fp32
    norm_weights   list of 1 or 2 [5632] bf16; normed_j = RMSNorm(read_j) * g_j with eps
    streams_out    None (allocate) or a [T, 3 * 5632] bf16 destination, possibly `streams` itself (in place)
    T may be 0 (empty outputs, no launch). Inputs other than streams_out are not modified. CUDA-graph capturable.

Coverage: SM90 only (thread-block clusters, PDL), bf16 only, exactly 3 streams of width 5632 (the reduction order below
is flashinfer's for H = 5632); everything else stays on the eager ops (torch.matmul read, addcmul write, RMSNorm).

Numerics (bit-exact to the eager ops on SM90, streams and normed outputs alike):
  * write / MoE add / read: the fp32 formulas above, every bf16 rounding point of the eager ops kept.
  * RMSNorm reproduces flashinfer's CuTe RMSNormKernel for H=5632 on SM90 (cluster_n 1, 64 threads per row, 16-byte
    vectors, 11 vector blocks per thread) bit for bit: flashinfer thread t (0..63) owns columns 512*vb + 8*t + v
    (vb 0..10, v 0..7) and accumulates fma(x, x, acc) from 0 in (vb, v) order; a butterfly (xor 1, 2, 4, 8, 16) inside
    each warp, i.e. an adjacent pairwise tree over t; then w0 + w1; mean = div.rn(sum, 5632); rstd =
    rsqrt.approx.ftz(mean + eps); y = bf16((x * rstd) * w).
    The order depends neither on T, nor on the launch config, nor on the row position (row-invariant by construction).

Kernel: one CTA cluster of C CTAs per token row (C = 1, 2, 4 or 8 by T). CTA k of the cluster owns the flashinfer
threads t in [k*64/C, (k+1)*64/C), i.e. columns 512*vb + [k*512/C, (k+1)*512/C) of every vector block, so each of
the 64 per-thread fma chains lives entirely inside one CTA:
  1. parameters (coefficients, norm weights) are loaded, then griddepcontrol.wait (PDL), then launch_dependents;
  2. all of the CTA's streams / update loads are issued (vector blocks 0-7, 8-9, 10 as three tiles, no masking),
     then the write (+ MoE add) and the read(s) are computed, the new streams stored, the bf16 pre-norm read(s) put in
     shared memory and kept in registers (in place is safe: a thread stores only what it loaded, except for tiles
     whose layout replicates elements across warps, which get a CTA barrier between all loads and their stores);
  3. NREAD*64/C threads run the chains (inline PTX) and the flashinfer butterfly over their t range; one value per
     group of up to 32 t goes to shared memory of every CTA of the cluster (DSMEM, mapa + st.shared::cluster);
  4. cluster barrier (release / acquire); every thread finishes the adjacent tree over the (64/G) group sums,
     div.rn, + eps, rsqrt.approx.ftz; normalises its registers and stores.
Everything that touches data written by an earlier kernel (streams, updates) or read by a later kernel comes after
griddepcontrol.wait.
Host: after the first JIT launch of a constexpr combination, launches go through the compiled launcher (~40 us less
host time per call; matters for the eager prefill path), falling back to the JIT call when a pointer is not 16-byte
aligned.
"""

from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

# The only shape served; the RMSNorm reduction order below is flashinfer's for this width.
NUM_STREAMS = 3
HIDDEN_SIZE = 5632
D = gl.constexpr(HIDDEN_SIZE)
WIDTH = gl.constexpr(NUM_STREAMS * HIDDEN_SIZE)
_D = HIDDEN_SIZE
_WIDTH = NUM_STREAMS * HIDDEN_SIZE


# ----------------------------------------------------------------------------------------------------------- layouts


@gluon.constexpr_function
def _cga(c, rank):
    """CTA bases for a tensor whose last dim (of 512 columns per vector block) is split in c blocks across the cluster."""
    out = []
    k = 1
    while k < c:
        out.append([0] * (rank - 1) + [k])  # in units of the per-CTA tile
        k *= 2
    return out


@gluon.constexpr_function
def _tile_layout(nr, c, nw):
    """[nr, 512] tile, each CTA of a c-cluster owning 512/c contiguous columns, nw warps, no replication."""
    cc = 512 // c
    per_thread = max(1, nr * cc // (32 * nw))
    spt_c = min(8, per_thread, cc)
    tc = min(32, cc // spt_c)
    tr = 32 // tc
    wc = max(1, cc // (spt_c * tc))
    wr = nw // wc
    spt_r = max(1, nr // (tr * wr))
    return gl.BlockedLayout([spt_r, spt_c], [tr, tc], [wr, wc], [1, 0], _cga(c, 2))


@gluon.constexpr_function
def _smem_layout(c):
    return gl.SwizzledSharedLayout(1, 1, 1, [1, 0], _cga(c, 2))


@gluon.constexpr_function
def _part_layout(c):
    return gl.SwizzledSharedLayout(1, 1, 1, [0], [[0]] * (c.bit_length() - 1))


@gluon.constexpr_function
def _chain_asm(c, nread):
    """Chain + in-CTA butterfly + DSMEM push. Operands: $0 = smem of read 0, $1 = smem of read 1, $2 = part buffer.
    Thread i < nread*64/c: j = i // (64/c) (read), tl = i % (64/c) (local flashinfer thread, t = rank*64/c + tl).
    bf16 r at local smem byte offset 2*(vb*cc + 8*tl + v). Partial of group g (G consecutive t, G = min(32, 64/c))
    goes to part[j*n + global group index] of every CTA, n = 64/G."""
    tpc = 64 // c
    g = min(32, tpc)
    n = 64 // g
    nch = nread * tpc
    cc = 512 // c
    mask = "-1" if nch >= 32 else str((1 << nch) - 1)
    L = [
        "{",
        ".reg .pred %wp;",
        ".reg .u32 %ti, %tl, %j, %base, %a, %la, %ra, %gi, %rk, %hi, %s0, %s1, %pb;",
        ".reg .b32 %q<4>;",
        ".reg .f32 %acc, %x<8>, %sh;",
        "mov.u32 %ti, %tid.x;",
        f"setp.lt.u32 %wp, %ti, {nch};",
        "@!%wp bra CHD_${:uid};",
        "mov.u32 %rk, %cluster_ctarank;",
        "shl.b32 %hi, %rk, 24;",
        "or.b32 %s0, $0, %hi;",
        "or.b32 %s1, $1, %hi;",
        "or.b32 %pb, $2, %hi;",
        f"and.b32 %tl, %ti, {tpc - 1};",
        f"shr.u32 %j, %ti, {tpc.bit_length() - 1};",
        "setp.eq.u32 %wp, %j, 0;",
        "selp.u32 %base, %s0, %s1, %wp;",
        "mad.lo.u32 %a, %tl, 16, %base;",
        "mov.f32 %acc, 0f00000000;",
    ]
    for vb in range(11):
        L.append(f"ld.shared.v4.b32 {{%q0, %q1, %q2, %q3}}, [%a+{vb * 2 * cc}];")
        for k in range(4):
            L.append(f"shl.b32 %x{2 * k}, %q{k}, 16;")
            L.append(f"and.b32 %x{2 * k + 1}, %q{k}, -65536;")
        for v in range(8):
            L.append(f"fma.rn.f32 %acc, %x{v}, %x{v}, %acc;")
    off = 1
    while off < g:
        L.append(f"shfl.sync.bfly.b32 %sh, %acc, {off}, 31, {mask};")
        L.append("add.f32 %acc, %sh, %acc;")
        off *= 2
    # group leader pushes its group sum
    L += [
        f"and.b32 %gi, %tl, {g - 1};",
        "setp.eq.u32 %wp, %gi, 0;",
        "@!%wp bra CHD_${:uid};",
    ]
    if c > 1:
        L.append(
            f"shr.u32 %gi, %tl, {g.bit_length() - 1};"
        )  # group index inside this CTA
        L.append(f"mad.lo.u32 %gi, %rk, {tpc // g}, %gi;")
    else:
        L.append(f"shr.u32 %gi, %tl, {g.bit_length() - 1};")
    L.append(f"mad.lo.u32 %gi, %j, {n}, %gi;")
    L.append("mad.lo.u32 %la, %gi, 4, %pb;")
    if c > 1:
        for r in range(c):
            L.append(f"mapa.shared::cluster.u32 %ra, %la, {r};")
            L.append("st.shared::cluster.f32 [%ra], %acc;")
    else:
        L.append("st.shared.f32 [%la], %acc;")
    L += ["CHD_${:uid}:", "}"]
    return "\n".join(L)


@gluon.constexpr_function
def _rstd_asm(c, j):
    """Every thread: adjacent pairwise tree over the n group sums of read j, then div.rn, + eps, rsqrt.approx.ftz.
    $0 = out rstd, $1 = part buffer, $2 = eps."""
    tpc = 64 // c
    g = min(32, tpc)
    n = 64 // g
    L = [
        "{",
        ".reg .f32 %p<8>;",
        ".reg .u32 %hi, %pb;",
        "mov.u32 %hi, %cluster_ctarank;",
        "shl.b32 %hi, %hi, 24;",
        "or.b32 %pb, $1, %hi;",
    ]
    for i in range(n):
        L.append(f"ld.shared.f32 %p{i}, [%pb+{4 * (j * n + i)}];")
    m = n
    while m > 1:
        for i in range(m // 2):
            L.append(f"add.f32 %p{i}, %p{2 * i}, %p{2 * i + 1};")
        m //= 2
    L += [
        "div.rn.f32 %p0, %p0, 0f45B00000;",
        "add.f32 %p0, %p0, $2;",
        "rsqrt.approx.ftz.f32 $0, %p0;",
        "}",
    ]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------- pieces


@gluon.jit
def _offs(VB0: gl.constexpr, NR: gl.constexpr, C: gl.constexpr, NW: gl.constexpr):
    L: gl.constexpr = _tile_layout(NR, C, NW)
    r = gl.arange(0, NR, layout=gl.SliceLayout(1, L))
    col = gl.arange(0, 512, layout=gl.SliceLayout(0, L))
    return (VB0 + r)[:, None] * 512 + col[None, :]


@gluon.jit
def _load_chunk(
    s_row,
    u_row,
    u2_row,
    VB0: gl.constexpr,
    NR: gl.constexpr,
    C: gl.constexpr,
    NW: gl.constexpr,
    WRITE: gl.constexpr,
    ADD2: gl.constexpr,
):
    o = _offs(VB0, NR, C, NW)
    x0 = gl.load(s_row + o)
    x1 = gl.load(s_row + D + o)
    x2 = gl.load(s_row + 2 * D + o)
    if WRITE:
        u = gl.load(u_row + o)
        if ADD2:
            u2 = gl.load(u2_row + o)
        else:
            u2 = u
    else:
        u = x0
        u2 = x0
    return x0, x1, x2, u, u2


@gluon.jit
def _compute_chunk(
    x0,
    x1,
    x2,
    u,
    u2,
    so_row,
    sm0,
    sm1,
    VB0: gl.constexpr,
    NR: gl.constexpr,
    C: gl.constexpr,
    NW: gl.constexpr,
    g0,
    g1,
    g2,
    w0,
    w1,
    w2,
    a0,
    a1,
    a2,
    b0,
    b1,
    b2,
    WRITE: gl.constexpr,
    ADD2: gl.constexpr,
    NREAD: gl.constexpr,
):
    o = _offs(VB0, NR, C, NW)
    y0 = x0.to(gl.float32)
    y1 = x1.to(gl.float32)
    y2 = x2.to(gl.float32)
    if WRITE:
        uf = u.to(gl.float32)
        if ADD2:
            uf = (u2.to(gl.float32) + uf).to(gl.bfloat16).to(gl.float32)
        n0 = ((y0 * g0).to(gl.bfloat16).to(gl.float32) + uf * w0).to(gl.bfloat16)
        n1 = ((y1 * g1).to(gl.bfloat16).to(gl.float32) + uf * w1).to(gl.bfloat16)
        n2 = ((y2 * g2).to(gl.bfloat16).to(gl.float32) + uf * w2).to(gl.bfloat16)
        gl.store(so_row + o, n0)
        gl.store(so_row + D + o, n1)
        gl.store(so_row + 2 * D + o, n2)
        y0 = n0.to(gl.float32)
        y1 = n1.to(gl.float32)
        y2 = n2.to(gl.float32)
    r0 = ((y0 * a0 + y1 * a1) + y2 * a2).to(gl.bfloat16)
    sm0.slice(VB0, NR, dim=0).store(r0)
    if NREAD == 2:
        r1 = ((y0 * b0 + y1 * b1) + y2 * b2).to(gl.bfloat16)
        sm1.slice(VB0, NR, dim=0).store(r1)
    else:
        r1 = r0
    return r0, r1


@gluon.jit
def _load_w(
    w_ptr, VB0: gl.constexpr, NR: gl.constexpr, C: gl.constexpr, NW: gl.constexpr
):
    return gl.load(w_ptr + _offs(VB0, NR, C, NW))


@gluon.jit
def _norm_chunk(
    r,
    rstd,
    g,
    o_row,
    VB0: gl.constexpr,
    NR: gl.constexpr,
    C: gl.constexpr,
    NW: gl.constexpr,
):
    o = _offs(VB0, NR, C, NW)
    gl.store(o_row + o, ((r.to(gl.float32) * rstd) * g.to(gl.float32)).to(gl.bfloat16))


@gluon.jit
def _wr_group_kernel(
    S,
    U,
    U2,
    RET,
    WRF,
    RD0,
    RD1,
    NW0,
    NW1,
    SO,
    O0,
    O1,
    eps,
    WRITE: gl.constexpr,
    ADD2: gl.constexpr,
    NREAD: gl.constexpr,
    C: gl.constexpr,
    NW: gl.constexpr,
):
    row = gl.program_id(0).to(gl.int64)
    if (
        C > 1
    ):  # all CTAs of the cluster are running before any DSMEM access (wait below)
        gl.inline_asm(
            "barrier.cluster.arrive.relaxed.aligned;", "", [], (), is_pure=False
        )
    # parameters (never written by a kernel of the forward): safe before the PDL wait
    a0 = gl.load(RD0).to(gl.float32)
    a1 = gl.load(RD0 + 1).to(gl.float32)
    a2 = gl.load(RD0 + 2).to(gl.float32)
    if NREAD == 2:
        b0 = gl.load(RD1).to(gl.float32)
        b1 = gl.load(RD1 + 1).to(gl.float32)
        b2 = gl.load(RD1 + 2).to(gl.float32)
    else:
        b0 = a0
        b1 = a1
        b2 = a2
    if WRITE:
        g0 = gl.load(RET).to(gl.float32)
        g1 = gl.load(RET + 1).to(gl.float32)
        g2 = gl.load(RET + 2).to(gl.float32)
        w0 = gl.load(WRF).to(gl.float32)
        w1 = gl.load(WRF + 1).to(gl.float32)
        w2 = gl.load(WRF + 2).to(gl.float32)
    else:
        g0 = a0
        g1 = a0
        g2 = a0
        w0 = a0
        w1 = a0
        w2 = a0
    ga0 = _load_w(NW0, 0, 8, C, NW)
    gb0 = _load_w(NW0, 8, 2, C, NW)
    gc0 = _load_w(NW0, 10, 1, C, NW)
    if NREAD == 2:
        ga1 = _load_w(NW1, 0, 8, C, NW)
        gb1 = _load_w(NW1, 8, 2, C, NW)
        gc1 = _load_w(NW1, 10, 1, C, NW)
    else:
        ga1 = ga0
        gb1 = gb0
        gc1 = gc0
    gl.inline_asm("griddepcontrol.wait;", "", [], (), is_pure=False)
    gl.inline_asm("griddepcontrol.launch_dependents;", "", [], (), is_pure=False)

    s_row = S + row * WIDTH
    so_row = SO + row * WIDTH
    u_row = U + row * D
    u2_row = U2 + row * D
    SL: gl.constexpr = _smem_layout(C)
    sm0 = gl.allocate_shared_memory(gl.bfloat16, [16, 512], SL)
    if NREAD == 2:
        sm1 = gl.allocate_shared_memory(gl.bfloat16, [16, 512], SL)
    else:
        sm1 = sm0
    part = gl.allocate_shared_memory(gl.float32, [16], _part_layout(C))

    # all loads first (the stores below may alias them in place)
    xa0, xa1, xa2, ua, u2a = _load_chunk(s_row, u_row, u2_row, 0, 8, C, NW, WRITE, ADD2)
    xb0, xb1, xb2, ub, u2b = _load_chunk(s_row, u_row, u2_row, 8, 2, C, NW, WRITE, ADD2)
    xc0, xc1, xc2, uc, u2c = _load_chunk(
        s_row, u_row, u2_row, 10, 1, C, NW, WRITE, ADD2
    )
    # In-place safety (streams_out == streams): a chunk with fewer columns per CTA than threads (e.g. the 1-row chunk with
    # C = 8, 4 warps: 64 columns, 128 threads) has a layout that replicates elements across warps, and a replicated store
    # is issued by one replica only, so a warp could store a column before its replica warp has loaded it. A barrier
    # before the first replicated chunk's stores orders all the CTA's loads (issued above) before them. Without
    # replication each thread stores only what it loaded itself, and no barrier is needed.
    if WRITE and (8 * 512 // C < 32 * NW):
        gl.barrier()
    ra0, ra1 = _compute_chunk(
        xa0,
        xa1,
        xa2,
        ua,
        u2a,
        so_row,
        sm0,
        sm1,
        0,
        8,
        C,
        NW,
        g0,
        g1,
        g2,
        w0,
        w1,
        w2,
        a0,
        a1,
        a2,
        b0,
        b1,
        b2,
        WRITE,
        ADD2,
        NREAD,
    )
    if WRITE and (2 * 512 // C < 32 * NW) and not (8 * 512 // C < 32 * NW):
        gl.barrier()
    rb0, rb1 = _compute_chunk(
        xb0,
        xb1,
        xb2,
        ub,
        u2b,
        so_row,
        sm0,
        sm1,
        8,
        2,
        C,
        NW,
        g0,
        g1,
        g2,
        w0,
        w1,
        w2,
        a0,
        a1,
        a2,
        b0,
        b1,
        b2,
        WRITE,
        ADD2,
        NREAD,
    )
    if WRITE and (1 * 512 // C < 32 * NW) and not (2 * 512 // C < 32 * NW):
        gl.barrier()
    rc0, rc1 = _compute_chunk(
        xc0,
        xc1,
        xc2,
        uc,
        u2c,
        so_row,
        sm0,
        sm1,
        10,
        1,
        C,
        NW,
        g0,
        g1,
        g2,
        w0,
        w1,
        w2,
        a0,
        a1,
        a2,
        b0,
        b1,
        b2,
        WRITE,
        ADD2,
        NREAD,
    )
    gl.barrier()
    if C > 1:
        gl.inline_asm("barrier.cluster.wait.aligned;", "", [], (), is_pure=False)
    gl.inline_asm(_chain_asm(C, NREAD), "r,r,r", [sm0, sm1, part], (), is_pure=False)
    if C > 1:
        gl.inline_asm(
            "barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;",
            "",
            [],
            (),
            is_pure=False,
        )
    else:
        gl.barrier()
    rs0 = gl.inline_asm(
        _rstd_asm(C, 0), "=f,r,f", [part, eps], gl.float32, is_pure=False
    )
    if NREAD == 2:
        rs1 = gl.inline_asm(
            _rstd_asm(C, 1), "=f,r,f", [part, eps], gl.float32, is_pure=False
        )
    else:
        rs1 = rs0
    o0_row = O0 + row * D
    _norm_chunk(ra0, rs0, ga0, o0_row, 0, 8, C, NW)
    _norm_chunk(rb0, rs0, gb0, o0_row, 8, 2, C, NW)
    _norm_chunk(rc0, rs0, gc0, o0_row, 10, 1, C, NW)
    if NREAD == 2:
        o1_row = O1 + row * D
        _norm_chunk(ra1, rs1, ga1, o1_row, 0, 8, C, NW)
        _norm_chunk(rb1, rs1, gb1, o1_row, 8, 2, C, NW)
        _norm_chunk(rc1, rs1, gc1, o1_row, 10, 1, C, NW)


# ----------------------------------------------------------------------------------------------------------- host


def _config(T: int):
    """(cluster size C, warps per CTA), picked by graph-timed sweeps of whole forwards on H200 (T = 1..217) and by the
    eager prefill groups (T = 2048 / 8192). The numerics do not depend on it."""
    if T <= 8:
        return 8, 4
    if T <= 24:
        return 4, 4
    if T <= 256:
        return 1, 16
    return 1, 8


# Compiled-launcher cache: the Gluon JIT call costs ~40 us of host time per launch (binding, specialisation key, cache
# lookup), which makes eager prefill host bound. After the first JIT launch of a constexpr combination, later launches
# go straight to the compiled launcher. Safe because nothing the JIT specialises on can change between calls with the
# same key: all twelve pointers are required to be 16-byte aligned (else the JIT path is taken), there are no integer
# arguments, eps is always passed as fp32, dtypes are fixed (checked), and the device is part of the key.
_LAUNCHERS: dict = {}


def _launch(T, args, write, add2, nread, c, nw, dev):
    consts = (write, add2, nread, c, nw)
    aligned = all(a.data_ptr() % 16 == 0 for a in args[:12])
    key = (dev.index, consts)
    ent = _LAUNCHERS.get(key) if aligned else None
    if ent is None:
        ck = _wr_group_kernel[(T,)](
            *args,
            WRITE=write,
            ADD2=add2,
            NREAD=nread,
            C=c,
            NW=nw,
            num_warps=nw,
            num_ctas=c,
            launch_pdl=True,
        )
        if aligned:
            _LAUNCHERS[key] = (ck.run, ck.function, ck.packed_metadata)
        return
    run, fn, meta = ent
    run(
        T,
        1,
        1,
        torch.cuda.current_stream(dev).cuda_stream,
        fn,
        meta,
        None,
        None,
        None,
        *args,
        *consts,
    )


def wide_residual_group(
    streams,
    update,
    update2,
    retention,
    write_factors,
    read_factors,
    norm_weights,
    eps,
    streams_out=None,
):
    T, width = streams.shape
    assert (
        width == _WIDTH and streams.dtype == torch.bfloat16 and streams.is_contiguous()
    )
    nread = len(read_factors)
    assert nread in (1, 2) and len(norm_weights) == nread
    write = update is not None
    dev = streams.device
    if write:
        new = (
            streams_out
            if streams_out is not None
            else torch.empty((T, _WIDTH), dtype=streams.dtype, device=dev)
        )
    else:
        new = streams
    normed = [
        torch.empty((T, _D), dtype=streams.dtype, device=dev) for _ in range(nread)
    ]
    if T == 0:
        return new, normed
    add2 = write and update2 is not None
    u = update if write else streams
    u2 = update2 if add2 else u
    ret = retention if write else read_factors[0]
    wrf = write_factors if write else read_factors[0]
    rd1 = read_factors[1] if nread == 2 else read_factors[0]
    nw1 = norm_weights[1] if nread == 2 else norm_weights[0]
    o1 = normed[1] if nread == 2 else normed[0]
    for t in (u, u2, ret, wrf, read_factors[0], rd1, norm_weights[0], nw1):
        assert t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == dev
    c, nw = _config(T)
    _launch(
        T,
        (
            streams,
            u,
            u2,
            ret,
            wrf,
            read_factors[0],
            rd1,
            norm_weights[0],
            nw1,
            new,
            normed[0],
            o1,
            float(eps),
        ),
        write,
        add2,
        nread,
        c,
        nw,
        dev,
    )
    return new, normed

// Gathered up GEMM of the SM90 fused routed experts: persistent, warp-specialized, over (128-row block,
// 128-channel group) items; reads the routed_moe_fp8_sm90.relayout_w13_ block layout of w13.
// Row layout shared with the route kernel in routed_moe_fp8_prefill_sm90.py: an expert's rows are contiguous and
// padded to 128; row_tok[row] is the token or -1 (reads the zero row M of x); midx[row] is the expert or -1.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>
#include <cuda_fp8.h>

namespace sglang {

namespace routed_moe_fp8_up_sm90 {


constexpr int BM = 128, BK = 128, KD = 2048, NKB = KD / BK, NI = 512, NE = 256;
constexpr int STAGES = 4;
constexpr int SM_D = 0;                       // fp8 act tile [128][128], 128B-swizzled (TMA store source)
constexpr int SM_A = 16384;                   // STAGES x [128 rows][128 B] gathered x rows, 128B-swizzled
constexpr int SM_B = SM_A + STAGES * 16384;   // STAGES x 2 x [128 rows][128 B] weights: (gate 64 | up 64) x 2 halves
constexpr int SM_SFA = SM_B + STAGES * 32768; // STAGES x 128 fp32 x scales
constexpr int SM_BAR = SM_SFA + STAGES * 512; // full[STAGES], empty[STAGES]
constexpr int SMEM_BYTES = SM_BAR + 2 * STAGES * 8 + 1024;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile("{\n.reg .pred P1;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE_%=;\nbra WAIT_%=;\nDONE_%=:\n}" :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_arrive_tx(uint32_t a, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, uint32_t n) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
                 :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_store(const CUtensorMap* m, uint32_t src, int c0, int c1) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" :: "l"(m), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void wgmma128(uint64_t da, uint64_t db, float* d, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "l"(da), "l"(db), "r"(scale_d));
}
// K-major, 128B swizzle, SBO 1024 (8 rows x 128 B)
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
    return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

__global__ void __launch_bounds__(384, 1)
up_kernel(const __grid_constant__ CUtensorMap tm_w, const __grid_constant__ CUtensorMap tm_act,
          const uint8_t* __restrict__ xq, const float* __restrict__ xs, const int* __restrict__ row_tok,
          const int* __restrict__ midx, const int* __restrict__ total_ptr, const int* __restrict__ blist,
          const float* __restrict__ s13,
          float* __restrict__ a2sT, int EM, int M)
{
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
    const uint32_t sb = smem_u32(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    auto full_bar = [&](int s) { return sb + SM_BAR + 8 * s; };
    auto empty_bar = [&](int s) { return sb + SM_BAR + 8 * (STAGES + s); };
    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) { mbar_init(full_bar(s), 129); mbar_init(empty_bar(s), 8); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int nitems = (__ldg(total_ptr) / BM) * 4;

    if (warp >= 8) {
        // ---------------- producer warpgroup: cp.async gather of x rows + scales, TMA weight tiles
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
        const int pt = tid - 256, c = pt & 7, rb = pt >> 3;
        const uint32_t a_off = (uint32_t)(rb * 128 + ((c ^ (rb & 7)) << 4));
        int stage = 0; uint32_t phase = 0;
        // Load the next item's routing metadata while the current one streams.
        int item = blockIdx.x;
        int e_n = 0, tks_n = 0, tok_n[8];
        if (item < nitems) {
            const int m0 = __ldg(blist + (item >> 2)) * BM;
            e_n = __ldg(midx + m0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) tok_n[i] = __ldg(row_tok + m0 + rb + 16 * i);
            tks_n = __ldg(row_tok + m0 + pt);
        }
        #pragma unroll 1
        for (; item < nitems; item += gridDim.x) {
            const int g = item & 3;
            int tok[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) tok[i] = tok_n[i] >= 0 ? tok_n[i] : M;
            const int tks = tks_n >= 0 ? tks_n : M;
            const int wrow = (e_n * 4 + g) * 16 * 256;  // blocked layout: first row of block (e, g, kb=0)
            const int nx = item + gridDim.x;
            if (nx < nitems) {
                const int m1 = __ldg(blist + (nx >> 2)) * BM;
                e_n = __ldg(midx + m1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) tok_n[i] = __ldg(row_tok + m1 + rb + 16 * i);
                tks_n = __ldg(row_tok + m1 + pt);
            }
            const float* ssrc = xs + (int64_t)tks * NKB;
            #pragma unroll 1
            for (int kb = 0; kb < NKB; ++kb) {
                mbar_wait(empty_bar(stage), phase ^ 1);
                const uint32_t a_s = sb + SM_A + stage * 16384 + a_off;
                #pragma unroll
                for (int i = 0; i < 8; ++i) cp16(a_s + i * 2048, xq + (int64_t)tok[i] * KD + c * 16 + kb * BK, 16u);
                cp4(sb + SM_SFA + stage * 512 + pt * 4, ssrc + kb, 4u);
                cp_arrive_noinc(full_bar(stage));
                if (pt == 0) {
                    mbar_arrive_tx(full_bar(stage), 32768);
                    const uint32_t b_s = sb + SM_B + stage * 32768;
                    tma_load(b_s, &tm_w, full_bar(stage), 0, wrow + kb * 256);               // gate rows [128g, +128)
                    tma_load(b_s + 16384, &tm_w, full_bar(stage), 0, wrow + kb * 256 + 128);   // up rows   [512 + 128g, +128)
                }
                if (++stage == STAGES) { stage = 0; phase ^= 1; }
            }
        }
    } else {
        // ---------------- math warpgroups: rows [64w, 64w + 64) of the 128-row block
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
        const int w = warp >> 2, wl = warp & 3;
        const int r0 = wl * 16 + (lane >> 2);          // row in the warpgroup's 64 (r1 = r0 + 8)
        int stage = 0; uint32_t phase = 0;
        int e_n = 0, v_n = -1, mb_n = 0;
        if ((int)blockIdx.x < nitems) {
            const int m0 = __ldg(blist + (blockIdx.x >> 2)) * BM;
            e_n = __ldg(midx + m0); v_n = __ldg(row_tok + m0 + 64 * w); mb_n = m0;
        }
        #pragma unroll 1
        for (int item = blockIdx.x; item < nitems; item += gridDim.x) {
            const int m0 = mb_n, g = item & 3;
            const int e = e_n;
            const bool valid = v_n >= 0;
            if (item + (int)gridDim.x < nitems) {
                const int m1 = __ldg(blist + ((item + gridDim.x) >> 2)) * BM;
                e_n = __ldg(midx + m1); v_n = __ldg(row_tok + m1 + 64 * w); mb_n = m1;
            }
            const float* sg = s13 + e * 128 + g * NKB;
            const float* su = s13 + e * 128 + (4 + g) * NKB;
            float f0[64], f1[64], acc[64];
            #pragma unroll
            for (int i = 0; i < 64; ++i) { f0[i] = 0.f; f1[i] = 0.f; }
            float sbg = __ldg(sg), sbu = __ldg(su);
            #pragma unroll 4
            for (int kb = 0; kb < NKB; ++kb) {
                const int kn = kb + 1 < NKB ? kb + 1 : kb;
                const float nbg = __ldg(sg + kn), nbu = __ldg(su + kn);
                mbar_wait(full_bar(stage), phase);
                if (valid) {
                    const float* sfa = reinterpret_cast<const float*>(smem + SM_SFA + stage * 512) + 64 * w;
                    const float sa0 = sfa[r0], sa1 = sfa[r0 + 8];

                    const uint64_t da = make_desc(sb + SM_A + stage * 16384 + w * 8192);
                    const uint64_t db = make_desc(sb + SM_B + stage * 32768);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float* f = h == 0 ? f0 : f1;
                        #pragma unroll
                        for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
                        wg_fence();
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) wgmma128(da + 2 * k, db + 1024 * h + 2 * k, acc, k);
                        wg_commit();
                        #pragma unroll
                        for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
                        wg_wait0();
                        if (h == 1 && lane == 0) mbar_arrive(empty_bar(stage));
                        const float sbh = h == 0 ? sbg : sbu, s0 = sa0 * sbh, s1 = sa1 * sbh;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            f[4 * i + 0] += s0 * acc[4 * i + 0];
                            f[4 * i + 1] += s0 * acc[4 * i + 1];
                            f[4 * i + 2] += s1 * acc[4 * i + 2];
                            f[4 * i + 3] += s1 * acc[4 * i + 3];
                        }
                    }
                } else {
                    if (lane == 0) mbar_arrive(empty_bar(stage));
                }
                sbg = nbg; sbu = nbu;
                if (++stage == STAGES) { stage = 0; phase ^= 1; }
            }
            // SwiGLU in fp32: channel 8i + 2(lane%4) + (q&1) of the group = silu(f0 = gate) * (f1 = up), same position
            float amax0 = 0.f, amax1 = 0.f;
            #pragma unroll
            for (int j = 0; j < 64; ++j) {
                const float gt = f0[j];
                const float a = __fdividef(gt, 1.0f + __expf(-gt)) * f1[j];
                f0[j] = a;
                if ((j & 2) == 0) amax0 = fmaxf(amax0, fabsf(a)); else amax1 = fmaxf(amax1, fabsf(a));
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 2));
            const float a0 = fmaxf(amax0, 1e-10f), a1 = fmaxf(amax1, 1e-10f);
            const float inv0 = __frcp_rn(a0) * 448.0f, inv1 = __frcp_rn(a1) * 448.0f;
            // Per-warpgroup epilogue (own smem half, TMA store and named barrier), so it overlaps the other's WGMMAs.
            if ((tid & 127) == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            bar_sync(2 + w, 128);
            if (valid) {
                const int rr0 = 64 * w + r0, rr1 = rr0 + 8;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int col = 8 * i + 2 * (lane & 3);
                    const __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(
                        make_float2(f0[4 * i + 0] * inv0, f0[4 * i + 1] * inv0), __NV_SATFINITE, __NV_E4M3);
                    const __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(
                        make_float2(f0[4 * i + 2] * inv1, f0[4 * i + 3] * inv1), __NV_SATFINITE, __NV_E4M3);
                    *reinterpret_cast<__nv_fp8x2_storage_t*>(smem + SM_D + rr0 * 128 + (((col >> 4) ^ (rr0 & 7)) << 4) + (col & 15)) = q0;
                    *reinterpret_cast<__nv_fp8x2_storage_t*>(smem + SM_D + rr1 * 128 + (((col >> 4) ^ (rr1 & 7)) << 4) + (col & 15)) = q1;
                }
                if ((lane & 3) == 0) {
                    a2sT[(int64_t)g * EM + m0 + rr0] = a0 * (1.0f / 448.0f);
                    a2sT[(int64_t)g * EM + m0 + rr1] = a1 * (1.0f / 448.0f);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            bar_sync(2 + w, 128);
            if (valid && (tid & 127) == 0) {
                tma_store(&tm_act, sb + SM_D + w * 8192, 128 * g, m0 + 64 * w);
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
        }
        if ((tid & 127) == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
}

}  // namespace routed_moe_fp8_up_sm90

/**
 * \brief Gathered up GEMM + SwiGLU + fp8 quantization of the SM90 fused routed experts.
 *
 * \param xq      fp8 x [M + 1, 2048], row M all zero (read by padding rows)
 * \param xs      fp32 x scales [M + 1, 16]
 * \param row_tok int32 [EM]: token of each sorted row, -1 on padding rows
 * \param midx    int32 [EM]: expert of each sorted row, -1 on padding and unused rows
 * \param total   int32 [>= 1]: total[0] = padded rows in use (a multiple of 128)
 * \param blist   int32 [EM / 128]: 128-row blocks in processing order
 * \param w13     fp8 block-layout w13 [256 * 64, 256, 128]
 * \param s13     fp32 w13 block scales [256, 8, 16]
 * \param act     fp8 output [EM, 512]
 * \param a2s_t   fp32 output scales [4, EM] (MN-major)
 * \param num_sms persistent grid size
 */
inline void routed_moe_fp8_up_sm90_gemm(
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs,
    tvm::ffi::TensorView row_tok,
    tvm::ffi::TensorView midx,
    tvm::ffi::TensorView total,
    tvm::ffi::TensorView blist,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView a2s_t,
    int64_t num_sms) {
  using namespace host;
  namespace k = routed_moe_fp8_up_sm90;
  SymbolicSize MP{"num_tokens_plus_one"}, EM{"rows"}, NB{"blocks"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({MP, k::KD}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(xq);
  TensorMatcher({MP, k::NKB}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(xs);
  TensorMatcher({EM}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(row_tok).verify(midx);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(total);
  TensorMatcher({NB}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(blist);
  TensorMatcher({k::NE * (k::NI / k::BM) * k::NKB, 2 * k::BM, k::BK})  //
      .with_dtype<fp8_e4m3_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(128)
      .verify(w13);
  TensorMatcher({k::NE, 2 * k::NI / k::BK, k::NKB}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(s13);
  TensorMatcher({EM, k::NI}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(device).ensure_alignment(128).verify(act);
  TensorMatcher({k::NI / k::BK, EM}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(a2s_t);
  const int64_t em = EM.unwrap();
  CHECK_HOST(em % k::BM == 0 && NB.unwrap() == em / k::BM) << "rows " << em << " blocks " << NB.unwrap();
  CHECK_HOST(num_sms > 0) << "num_sms " << num_sms;
  const int32_t m = static_cast<int32_t>(MP.unwrap() - 1);
  const DLDevice dev = device.unwrap();
  const auto tm_w = tma::make_map(
      w13.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {128, static_cast<cuuint64_t>(k::NE) * 2 * k::NI * k::NKB},
      {128},
      {128, 128},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
  const auto tm_act = tma::make_map(
      act.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {k::NI, static_cast<cuuint64_t>(em)},
      {k::NI},
      {128, 64},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
  runtime::set_max_dynamic_smem_per_device<k::up_kernel>(dev, k::SMEM_BYTES);
  LaunchKernel(static_cast<uint32_t>(num_sms), 384, dev, k::SMEM_BYTES)(
      k::up_kernel,
      tm_w,
      tm_act,
      static_cast<const uint8_t*>(xq.data_ptr()),
      static_cast<const float*>(xs.data_ptr()),
      static_cast<const int*>(row_tok.data_ptr()),
      static_cast<const int*>(midx.data_ptr()),
      static_cast<const int*>(total.data_ptr()),
      static_cast<const int*>(blist.data_ptr()),
      static_cast<const float*>(s13.data_ptr()),
      static_cast<float*>(a2s_t.data_ptr()),
      static_cast<int>(em),
      m);
}

}  // namespace sglang

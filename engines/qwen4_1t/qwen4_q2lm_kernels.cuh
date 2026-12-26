#ifndef QWEN4_Q2LM_KERNELS_CUH
#define QWEN4_Q2LM_KERNELS_CUH

/*
 * qwen4_q2lm_kernels.cuh — Coalesced sm_75 / sm_86 Fused Q2LM 2-Bit Lloyd-Max
 * `__dp4a()` Expert GEMV & SC-051 Multi-Expert Draft Kernels for Qwen4-35B-A3B.
 *
 * Algebraic zero-LUT decode (`2*c - 3` in {-3,-1,+1,+3}, proved in Qwen4JoltFusionProofs.lean):
 *   sum_{i=0..63} (2*c_i - 3) * x_q[i] = 2 * sum(c_i * x_q[i]) - 3 * sum_q
 * Bit-exact integer match with CPU AVX2 `_mm_maddubs_epi16` in `qwen4_cpu_avx2_local.c`.
 * Strictly zero C++ STL (Clause 6), zero hot LUTs (AP-4), zero sm_75 LDGSTS.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>
#include "qwen4_cpu_avx2_local.h"

/* Spread 4x2-bit codes in byte `b` into signed int8x4 `{c0, c1, c2, c3}` in [0..3] (zero LUTs) */
__device__ __forceinline__ int q4_spread_q2_to_i8x4(uint32_t b) {
    uint32_t c0 = (b) & 3u;
    uint32_t c1 = (b >> 2u) & 3u;
    uint32_t c2 = (b >> 4u) & 3u;
    uint32_t c3 = (b >> 6u) & 3u;
    return (int)(c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u));
}

/* Warp-level Q2LM __dp4a() dot product over K (multiple of 64; 32 lanes cover 16-byte groups) */
__device__ __forceinline__ float dot_q2lm_row_warp_dp4a(
    const uint8_t* __restrict__ qs_row,
    const uint16_t* __restrict__ d_row,
    const int* __restrict__ sx_q8_i32, /* K/4 int32s (each holds 4 signed int8 activations) */
    const float* __restrict__ sx_sc,   /* K/64 group scales */
    const int* __restrict__ sx_sumq,   /* K/64 group integer sums */
    int K, int lane
) {
    const int ngrps = K >> 6; /* 32 for K=2048, 8 for K=512 */
    float acc = 0.0f;
    if (ngrps == 32) {
        /* Exact 1 group (64 weights = 16 bytes) per warp lane -> 100% coalesced, 0 loop overhead! */
        int g = lane;
        const uint4 packed16 = __ldg(reinterpret_cast<const uint4*>(qs_row + ((size_t)g << 4)));
        const int* x4 = sx_q8_i32 + (g << 4);
        int cdot = 0;
        uint32_t words[4] = { packed16.x, packed16.y, packed16.z, packed16.w };
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t u = words[w];
            cdot = __dp4a(q4_spread_q2_to_i8x4((u)       & 0xFFu), x4[w * 4 + 0], cdot);
            cdot = __dp4a(q4_spread_q2_to_i8x4((u >> 8u) & 0xFFu), x4[w * 4 + 1], cdot);
            cdot = __dp4a(q4_spread_q2_to_i8x4((u >> 16u)& 0xFFu), x4[w * 4 + 2], cdot);
            cdot = __dp4a(q4_spread_q2_to_i8x4((u >> 24u)& 0xFFu), x4[w * 4 + 3], cdot);
        }
        int dot = (cdot << 1) - 3 * sx_sumq[g];
        float sc = __half2float(__ushort_as_half(__ldg(d_row + g))) * sx_sc[g];
        acc = (float)dot * sc;
    } else {
        /* K = 512 (8 groups x 16 bytes = 128 bytes): 4 lanes per group (1 uint32 = 16 weights/lane) */
        int g = lane >> 2;
        int sub = lane & 3; /* 0..3 -> 4 bytes = 16 weights */
        uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(qs_row) + lane);
        const int* x4 = sx_q8_i32 + (lane << 2);
        int cdot = 0;
        cdot = __dp4a(q4_spread_q2_to_i8x4((u)       & 0xFFu), x4[0], cdot);
        cdot = __dp4a(q4_spread_q2_to_i8x4((u >> 8u) & 0xFFu), x4[1], cdot);
        cdot = __dp4a(q4_spread_q2_to_i8x4((u >> 16u)& 0xFFu), x4[2], cdot);
        cdot = __dp4a(q4_spread_q2_to_i8x4((u >> 24u)& 0xFFu), x4[3], cdot);
        /* Reduce the 4 sub-lanes within each group to get exact group dot */
        cdot += __shfl_xor_sync(0xFFFFFFFFu, cdot, 1);
        cdot += __shfl_xor_sync(0xFFFFFFFFu, cdot, 2);
        if (sub == 0) {
            int dot = (cdot << 1) - 3 * sx_sumq[g];
            float sc = __half2float(__ushort_as_half(__ldg(d_row + g))) * sx_sc[g];
            acc = (float)dot * sc;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

/* Shared-memory helper: quantize BF16 vector x[0..K-1] into 64-elem int8 groups (1 thread per group!) */
__device__ __forceinline__ void q4_sh_quantize_bf16_g64(
    const __nv_bfloat16* __restrict__ x_row,
    int K,
    int8_t* sx_q8,
    float* sx_sc,
    int* sx_sumq
) {
    int ngrps = K >> 6;
    for (int g = threadIdx.x; g < ngrps; g += blockDim.x) {
        const __nv_bfloat16* xp = x_row + (g << 6);
        float amax = 0.0f;
        float vals[64];
        #pragma unroll 4
        for (int i = 0; i < 64; ++i) {
            float v = __bfloat162float(__ldg(xp + i));
            vals[i] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int sq = 0;
        int8_t* dst = sx_q8 + (g << 6);
        #pragma unroll 4
        for (int i = 0; i < 64; ++i) {
            int q = __float2int_rn(vals[i] * inv);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            dst[i] = (int8_t)q;
            sq += q;
        }
        sx_sc[g] = sc;
        sx_sumq[g] = sq;
    }
}

/* Fused Q2LM __dp4a() gate_up + SwiGLU GEMV (M <= 8, Grid: dim3(Q4_AVX_INTER / 4, M), Block: 128) */
__global__ void kernel_gemv_q2lm_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ d_x,
    const int* __restrict__ d_ids,
    int single_tok_idx,
    const uint8_t* __restrict__ qs_gu,
    const uint16_t* __restrict__ d_gu,
    __nv_bfloat16* __restrict__ act_out
) {
    int m = blockIdx.y;
    int tok = (d_ids != NULL) ? d_ids[m] : single_tok_idx;
    const __nv_bfloat16* x_row = d_x + (size_t)tok * Q4_AVX_DIM;

    __shared__ alignas(16) int8_t sx_q8[Q4_AVX_DIM];
    __shared__ float sx_sc[Q4_AVX_DIM >> 6];
    __shared__ int   sx_sumq[Q4_AVX_DIM >> 6];
    q4_sh_quantize_bf16_g64(x_row, Q4_AVX_DIM, sx_q8, sx_sc, sx_sumq);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= Q4_AVX_INTER) return;

    const int* sx_i32 = reinterpret_cast<const int*>(sx_q8);
    const size_t row_qs_stride = Q4_AVX_DIM >> 2;
    const size_t row_d_stride  = Q4_AVX_DIM >> 6;
    float g_val = dot_q2lm_row_warp_dp4a(qs_gu + (size_t)j * row_qs_stride,
                                         d_gu  + (size_t)j * row_d_stride,
                                         sx_i32, sx_sc, sx_sumq, Q4_AVX_DIM, lane);
    float u_val = dot_q2lm_row_warp_dp4a(qs_gu + (size_t)(j + Q4_AVX_INTER) * row_qs_stride,
                                         d_gu  + (size_t)(j + Q4_AVX_INTER) * row_d_stride,
                                         sx_i32, sx_sc, sx_sumq, Q4_AVX_DIM, lane);
    if (lane == 0) {
        float silu_g = g_val / (1.0f + expf(-g_val));
        act_out[(size_t)m * Q4_AVX_INTER + j] = __float2bfloat16(silu_g * u_val);
    }
}

/* Fused Q2LM __dp4a() down_proj + weighted scatter-add (M <= 8, Grid: dim3(Q4_AVX_DIM / 4, M), Block: 128) */
__global__ void kernel_gemv_q2lm_down_scatter(
    const __nv_bfloat16* __restrict__ act_in,
    const int* __restrict__ d_ids,
    const float* __restrict__ d_wts,
    int single_tok_idx,
    float single_wt,
    const uint8_t* __restrict__ qs_dn,
    const uint16_t* __restrict__ d_dn,
    float* __restrict__ moe_acc
) {
    int m = blockIdx.y;
    const __nv_bfloat16* a_row = act_in + (size_t)m * Q4_AVX_INTER;

    __shared__ alignas(16) int8_t sx_q8[Q4_AVX_INTER];
    __shared__ float sx_sc[Q4_AVX_INTER >> 6];
    __shared__ int   sx_sumq[Q4_AVX_INTER >> 6];
    q4_sh_quantize_bf16_g64(a_row, Q4_AVX_INTER, sx_q8, sx_sc, sx_sumq);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= Q4_AVX_DIM) return;

    const int* sx_i32 = reinterpret_cast<const int*>(sx_q8);
    const size_t row_qs_stride = Q4_AVX_INTER >> 2;
    const size_t row_d_stride  = Q4_AVX_INTER >> 6;
    float acc = dot_q2lm_row_warp_dp4a(qs_dn + (size_t)r * row_qs_stride,
                                       d_dn  + (size_t)r * row_d_stride,
                                       sx_i32, sx_sc, sx_sumq, Q4_AVX_INTER, lane);
    if (lane == 0) {
        int tok = (d_ids != NULL) ? d_ids[m] : single_tok_idx;
        float wt = (d_wts != NULL) ? d_wts[m] : single_wt;
        atomicAdd(&moe_acc[(size_t)tok * Q4_AVX_DIM + r], acc * wt);
    }
}

/* Parallel GPU-only multi-expert Q2LM gate_up + SwiGLU for SC-051 draft (0 CPU syncs!) */
__global__ void kernel_gemv_draft_multi_q2lm_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ d_x,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    const int32_t* __restrict__ d_pick_slots,
    const int32_t* __restrict__ d_pick_cnt,
    __nv_bfloat16* __restrict__ act_out
) {
    int i_exp = blockIdx.y;
    if (i_exp >= *d_pick_cnt) return;
    int slot = d_pick_slots[i_exp];
    const uint8_t*  exp_base = d_vram_slab + (size_t)slot * slab_stride;
    const uint8_t*  qs_gu    = exp_base + Q4_Q2LM_GU_QS_OFF;
    const uint16_t* d_gu     = (const uint16_t*)(exp_base + Q4_Q2LM_GU_D_OFF);

    __shared__ alignas(16) int8_t sx_q8[Q4_AVX_DIM];
    __shared__ float sx_sc[Q4_AVX_DIM >> 6];
    __shared__ int   sx_sumq[Q4_AVX_DIM >> 6];
    q4_sh_quantize_bf16_g64(d_x, Q4_AVX_DIM, sx_q8, sx_sc, sx_sumq);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= Q4_AVX_INTER) return;

    const int* sx_i32 = reinterpret_cast<const int*>(sx_q8);
    const size_t row_qs_stride = Q4_AVX_DIM >> 2;
    const size_t row_d_stride  = Q4_AVX_DIM >> 6;
    float g_val = dot_q2lm_row_warp_dp4a(qs_gu + (size_t)j * row_qs_stride,
                                         d_gu  + (size_t)j * row_d_stride,
                                         sx_i32, sx_sc, sx_sumq, Q4_AVX_DIM, lane);
    float u_val = dot_q2lm_row_warp_dp4a(qs_gu + (size_t)(j + Q4_AVX_INTER) * row_qs_stride,
                                         d_gu  + (size_t)(j + Q4_AVX_INTER) * row_d_stride,
                                         sx_i32, sx_sc, sx_sumq, Q4_AVX_DIM, lane);
    if (lane == 0) {
        float silu_g = g_val / (1.0f + expf(-g_val));
        act_out[(size_t)i_exp * Q4_AVX_INTER + j] = __float2bfloat16(silu_g * u_val);
    }
}

/* Parallel GPU-only multi-expert Q2LM down_proj + scatter-add for SC-051 draft (0 CPU syncs!) */
__global__ void kernel_gemv_draft_multi_q2lm_down_scatter(
    const __nv_bfloat16* __restrict__ act_in,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    const int32_t* __restrict__ d_pick_slots,
    const float* __restrict__ d_pick_wts,
    const int32_t* __restrict__ d_pick_cnt,
    float* __restrict__ moe_acc
) {
    int i_exp = blockIdx.y;
    if (i_exp >= *d_pick_cnt) return;
    int slot = d_pick_slots[i_exp];
    float wt = d_pick_wts[i_exp];
    const uint8_t*  exp_base = d_vram_slab + (size_t)slot * slab_stride;
    const uint8_t*  qs_dn    = exp_base + Q4_Q2LM_DN_QS_OFF;
    const uint16_t* d_dn     = (const uint16_t*)(exp_base + Q4_Q2LM_DN_D_OFF);
    const __nv_bfloat16* a_row = act_in + (size_t)i_exp * Q4_AVX_INTER;

    __shared__ alignas(16) int8_t sx_q8[Q4_AVX_INTER];
    __shared__ float sx_sc[Q4_AVX_INTER >> 6];
    __shared__ int   sx_sumq[Q4_AVX_INTER >> 6];
    q4_sh_quantize_bf16_g64(a_row, Q4_AVX_INTER, sx_q8, sx_sc, sx_sumq);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= Q4_AVX_DIM) return;

    const int* sx_i32 = reinterpret_cast<const int*>(sx_q8);
    const size_t row_qs_stride = Q4_AVX_INTER >> 2;
    const size_t row_d_stride  = Q4_AVX_INTER >> 6;
    float acc = dot_q2lm_row_warp_dp4a(qs_dn + (size_t)r * row_qs_stride,
                                       d_dn  + (size_t)r * row_d_stride,
                                       sx_i32, sx_sc, sx_sumq, Q4_AVX_INTER, lane);
    if (lane == 0) {
        atomicAdd(&moe_acc[r], acc * wt);
    }
}

/* Add stay-local CPU AVX2 cold-expert output vector (T * 8 KiB) into GPU d_moe_acc */
__global__ void kernel_qwen4_add_cpu_cold_f32(
    float* __restrict__ d_moe_acc,
    const float* __restrict__ d_cpu_cold,
    int tok_idx,
    int dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        d_moe_acc[(size_t)tok_idx * dim + i] += d_cpu_cold[i];
    }
}

__global__ void kernel_qwen4_add_cpu_cold_f32_batch(
    float* __restrict__ d_moe_acc,
    const float* __restrict__ d_cpu_cold,
    int total_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) {
        d_moe_acc[i] += d_cpu_cold[i];
    }
}

/* Fast BF16 -> F32 copy for activation rows d_x [T, dim] to host */
__global__ void kernel_qwen4_bf16_row_to_f32(
    const __nv_bfloat16* __restrict__ d_x,
    float* __restrict__ d_out,
    int total_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) {
        d_out[i] = __bfloat162float(d_x[i]);
    }
}

#endif /* QWEN4_Q2LM_KERNELS_CUH */

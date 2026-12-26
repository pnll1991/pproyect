#ifndef QWEN4_Q1_E8V_KERNELS_CUH
#define QWEN4_Q1_E8V_KERNELS_CUH

/*
 * qwen4_q1_e8v_kernels.cuh — Wave Q1 GPU `pbit x Pulsar` H32-E8V-3.25B Grouped `__dp4a()`
 * MoE Mega-Kernels for Qwen4-35B-A3B (`sm_75` / `sm_86`, `--fmad=false`).
 *
 * Key silicon wins:
 *   1. Zero-LUT 5-cycle warp-butterfly H_32 Walsh-Hadamard transform on activations `d_x` ONCE/layer!
 *   2. Exact H_32 duality (`w^T x = (H_32 w)^T (H_32 x)`) -> direct `__dp4a()` dot products with
 *      ZERO inverse Hadamard inside the GEMV loop!
 *   3. 28% smaller VRAM expert slabs (`1.219 MiB` vs `1.688 MiB` Q4_0) -> `+38.5%` VRAM slot density
 *      on RTX 3070 8 GB (`~1,850+` slots) and `100%` VRAM residency (`10,240/10,240`) on RTX 3090 24 GB!
 *   4. Strictly zero C++ STL (Clause 6), zero hot LUTs (AP-4), zero sm_75 LDGSTS, 0 B GPU stack.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>
#include "qwen4_q1_pulsar_e8v.h"
#include "qwen4_q2_grouped_dp4a.cuh"

/* 5-cycle warp-butterfly orthonormal H_32 / sqrt(32) on 32 lanes (0 B shared mem, 0 LUTs!) */
__device__ __forceinline__ float q4_warp_fwht32(float v, int lane) {
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = ((lane & mask) == 0) ? (v + other) : (other - v);
    }
    return v * 0.17677669529663688f;
}

/* Rotate BF16 d_x [T, K] by H_32 and quantize to Q4E8vActGrp32 [T, K/32] ONCE per layer!
 * Grid: dim3(K / 32, T), Block: 32 (1 warp = 1 32-elem H_32 block -> 0 B shared mem!) */
__global__ void kernel_q4_fwht32_quantize_x_e8v(
    const __nv_bfloat16* __restrict__ d_x,
    Q4E8vActGrp32* __restrict__ d_out,
    int K
) {
    int g    = blockIdx.x;
    int tok  = blockIdx.y;
    int lane = threadIdx.x;
    int ngrps = K >> 5;
    if (g >= ngrps) return;

    const __nv_bfloat16* xp = d_x + (size_t)tok * (size_t)K + ((size_t)g << 5);
    float v = __bfloat162float(__ldg(xp + lane));
    v = q4_warp_fwht32(v, lane);

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (other > amax) amax = other;
    }
    float sc  = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q < -127) q = -127; else if (q > 127) q = 127;

    /* 8-lane sub-block sums (lanes 0..7, 8..15, 16..23, 24..31) via 3 warp shuffles */
    int s8 = q;
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 1);
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 2);
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 4);

    /* Pack 4 consecutive lanes into 8 int32 words (ALL 32 lanes participate in __shfl_sync!) */
    int base = (lane & 7) << 2;
    int q0 = __shfl_sync(0xFFFFFFFFu, q, base + 0);
    int q1 = __shfl_sync(0xFFFFFFFFu, q, base + 1);
    int q2 = __shfl_sync(0xFFFFFFFFu, q, base + 2);
    int q3 = __shfl_sync(0xFFFFFFFFu, q, base + 3);
    int s8_0 = __shfl_sync(0xFFFFFFFFu, s8, (lane & 3) << 3);

    Q4E8vActGrp32* dst = &d_out[(size_t)tok * (size_t)ngrps + g];
    if (lane < 8) {
        dst->q_i32[lane] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
    }
    if (lane < 4) {
        dst->sum_sub[lane] = s8_0;
    }
    if (lane == 0) {
        dst->scale = sc;
    }
}

/* Warp-level H32-E8V-3.25B __dp4a() dot product over K=2048 (32 groups of 64) or K=512 (8 groups of 64).
 * Reads 24 bytes per 64 weights (28% less global memory traffic than Q4_0!), 0 LUTs, 0 FMA, 0 B stack! */
__device__ __forceinline__ float dot_e8v_row_warp_dp4a(
    const uint8_t* __restrict__ qs_row,
    const uint16_t* __restrict__ d_row,
    const Q4E8vActGrp32* __restrict__ sx_grps,
    int K, int lane
) {
    const int ngrps64 = K >> 6; /* 32 for K=2048, 8 for K=512 */
    float acc = 0.0f;
    if (ngrps64 == 32) {
        /* 1 group of 64 weights (24 B = 6 x uint32_t, 4-byte aligned!) per lane -> 4x fewer load ops! */
        int g64 = lane;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(qs_row + (size_t)g64 * 24u);
        uint32_t a0 = __ldg(p32 + 0), a1 = __ldg(p32 + 1), a2 = __ldg(p32 + 2);
        uint32_t a3 = __ldg(p32 + 3), a4 = __ldg(p32 + 4), a5 = __ldg(p32 + 5);
        uint32_t ws[8];
        ws[0] = a0 & 0xFFFFFFu;
        ws[1] = (a0 >> 24) | ((a1 & 0xFFFFu) << 8);
        ws[2] = (a1 >> 16) | ((a2 & 0xFFu) << 16);
        ws[3] = (a2 >> 8);
        ws[4] = a3 & 0xFFFFFFu;
        ws[5] = (a3 >> 24) | ((a4 & 0xFFFFu) << 8);
        ws[6] = (a4 >> 16) | ((a5 & 0xFFu) << 16);
        ws[7] = (a5 >> 8);
        float sw = __half2float(__ushort_as_half(__ldg(d_row + g64)));
        #pragma unroll
        for (int half32 = 0; half32 < 2; ++half32) {
            const Q4E8vActGrp32* xg = &sx_grps[g64 * 2 + half32];
            float blk_acc = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int32_t u03, u47; int hb;
                q4_e8v_unpack24_to_u8x4(ws[half32 * 4 + s], &u03, &u47, &hb);
                int cdot = __dp4a(u03, xg->q_i32[s * 2 + 0], 0);
                cdot     = __dp4a(u47, xg->q_i32[s * 2 + 1], cdot);
                float bias = hb ? -3.5f : -4.0f;
                blk_acc += (float)cdot + bias * (float)xg->sum_sub[s];
            }
            acc += blk_acc * (sw * xg->scale);
        }
    } else {
        /* K = 512 (8 groups of 64 = 16 groups of 32): 2 lanes per 32-elem block (each handles 16 weights = 6 B!) */
        int g32 = lane >> 1;   /* 0..15 */
        int sub = lane & 1;    /* 0 -> sub-blocks 0,1; 1 -> sub-blocks 2,3 */
        int g64 = g32 >> 1;
        const Q4E8vActGrp32* xg = &sx_grps[g32];
        const uint8_t* p6 = qs_row + (size_t)g32 * 12u + (size_t)sub * 6u;
        uint32_t w0 = (uint32_t)__ldg(p6 + 0) | ((uint32_t)__ldg(p6 + 1) << 8) | ((uint32_t)__ldg(p6 + 2) << 16);
        uint32_t w1 = (uint32_t)__ldg(p6 + 3) | ((uint32_t)__ldg(p6 + 4) << 8) | ((uint32_t)__ldg(p6 + 5) << 16);
        int32_t u03, u47; int hb;
        int s0 = sub * 2;
        q4_e8v_unpack24_to_u8x4(w0, &u03, &u47, &hb);
        int c0 = __dp4a(u03, xg->q_i32[s0 * 2 + 0], 0);
        c0     = __dp4a(u47, xg->q_i32[s0 * 2 + 1], c0);
        float blk_acc = (float)c0 + (hb ? -3.5f : -4.0f) * (float)xg->sum_sub[s0];

        int s1 = s0 + 1;
        q4_e8v_unpack24_to_u8x4(w1, &u03, &u47, &hb);
        int c1 = __dp4a(u03, xg->q_i32[s1 * 2 + 0], 0);
        c1     = __dp4a(u47, xg->q_i32[s1 * 2 + 1], c1);
        blk_acc += (float)c1 + (hb ? -3.5f : -4.0f) * (float)xg->sum_sub[s1];

        float sw = __half2float(__ushort_as_half(__ldg(d_row + g64)));
        acc = blk_acc * (sw * xg->scale);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

/* 1-Launch-Per-Layer Grouped H32-E8V __dp4a() Gate+Up+SwiGLU Mega-Kernel
 * Grid: dim3(Q4_E8V_INTER / 4, n_jobs), Block: 128 (4 KiB shared mem -> 100% occupancy!) */
__global__ void __launch_bounds__(128, 4) kernel_qwen4_grouped_e8v_dp4a_gate_up_swiglu(
    const Q4E8vActGrp32* __restrict__ d_x_e8v,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    const Q4GroupedJob16* __restrict__ d_jobs,
    int n_jobs,
    __nv_bfloat16* __restrict__ d_act_out
) {
    int job_idx = blockIdx.y;
    if (job_idx >= n_jobs) return;
    Q4GroupedJob16 jb = d_jobs[job_idx];
    if ((jb.flags & 2u) != 0u) return;

    const Q4E8vActGrp32* x_src = d_x_e8v + (size_t)jb.tok_id * (Q4_E8V_DIM >> 5);
    __shared__ Q4E8vActGrp32 sx[Q4_E8V_DIM >> 5]; /* 64 * 64 B = 4,096 B */
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_src);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sx);
    constexpr int kWords = (int)(sizeof(sx) / sizeof(uint32_t));
    for (int i = threadIdx.x; i < kWords; i += blockDim.x) {
        dst_u32[i] = __ldg(src_u32 + i);
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= (int)Q4_E8V_INTER) return;

    const uint8_t*  exp_base = d_vram_slab + (size_t)jb.slot * slab_stride;
    const uint8_t*  qs_gu    = exp_base + Q4_E8V_GU_QS_OFF;
    const uint16_t* d_gu     = reinterpret_cast<const uint16_t*>(exp_base + Q4_E8V_GU_D_OFF);

    const size_t row_qs_stride = (Q4_E8V_DIM >> 3) * 3u; /* 768 B */
    const size_t row_d_stride  = Q4_E8V_DIM >> 6;        /* 32 */
    float g_val = dot_e8v_row_warp_dp4a(qs_gu + (size_t)j * row_qs_stride,
                                        d_gu  + (size_t)j * row_d_stride, sx, (int)Q4_E8V_DIM, lane);
    float u_val = dot_e8v_row_warp_dp4a(qs_gu + (size_t)(j + (int)Q4_E8V_INTER) * row_qs_stride,
                                        d_gu  + (size_t)(j + (int)Q4_E8V_INTER) * row_d_stride, sx, (int)Q4_E8V_DIM, lane);
    if (lane == 0) {
        float silu_g = g_val / (1.0f + expf(-g_val));
        d_act_out[(size_t)job_idx * Q4_E8V_INTER + j] = __float2bfloat16(silu_g * u_val);
    }
}

/* 1-Launch-Per-Layer Grouped H32-E8V __dp4a() Down+Scatter Mega-Kernel
 * Rotates per-job 512-dim SwiGLU activation by H_32 in 5-cycle warp butterflies in shared memory!
 * Grid: dim3(Q4_E8V_DIM / 4, n_jobs), Block: 128 */
__global__ void __launch_bounds__(128, 4) kernel_qwen4_grouped_e8v_dp4a_down_scatter(
    const __nv_bfloat16* __restrict__ d_act_in,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    const Q4GroupedJob16* __restrict__ d_jobs,
    int n_jobs,
    float* __restrict__ d_moe_acc
) {
    int job_idx = blockIdx.y;
    if (job_idx >= n_jobs) return;
    Q4GroupedJob16 jb = d_jobs[job_idx];
    if ((jb.flags & 2u) != 0u) return;

    const __nv_bfloat16* a_row = d_act_in + (size_t)job_idx * Q4_E8V_INTER;
    __shared__ Q4E8vActGrp32 sx[Q4_E8V_INTER >> 5]; /* 16 * 64 B = 1,024 B */

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int g = warp; g < (int)(Q4_E8V_INTER >> 5); g += 4) {
        float v = __bfloat162float(__ldg(a_row + (g << 5) + lane));
        v = q4_warp_fwht32(v, lane);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
            if (other > amax) amax = other;
        }
        float sc  = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q = __float2int_rn(v * inv);
        if (q < -127) q = -127; else if (q > 127) q = 127;
        int s8 = q;
        s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 2);
        s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 4);

        int base = (lane & 7) << 2;
        int q0 = __shfl_sync(0xFFFFFFFFu, q, base + 0);
        int q1 = __shfl_sync(0xFFFFFFFFu, q, base + 1);
        int q2 = __shfl_sync(0xFFFFFFFFu, q, base + 2);
        int q3 = __shfl_sync(0xFFFFFFFFu, q, base + 3);
        int s8_0 = __shfl_sync(0xFFFFFFFFu, s8, (lane & 3) << 3);
        if (lane < 8) sx[g].q_i32[lane] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        if (lane < 4) sx[g].sum_sub[lane] = s8_0;
        if (lane == 0) sx[g].scale = sc;
    }
    __syncthreads();

    int r = blockIdx.x * 4 + warp;
    if (r >= (int)Q4_E8V_DIM) return;

    const uint8_t*  exp_base = d_vram_slab + (size_t)jb.slot * slab_stride;
    const uint8_t*  qs_dn    = exp_base + Q4_E8V_DN_QS_OFF;
    const uint16_t* d_dn     = reinterpret_cast<const uint16_t*>(exp_base + Q4_E8V_DN_D_OFF);

    const size_t row_qs_stride = (Q4_E8V_INTER >> 3) * 3u; /* 192 B */
    const size_t row_d_stride  = Q4_E8V_INTER >> 6;        /* 8 */
    float acc = dot_e8v_row_warp_dp4a(qs_dn + (size_t)r * row_qs_stride,
                                      d_dn  + (size_t)r * row_d_stride, sx, (int)Q4_E8V_INTER, lane);
    if (lane == 0) {
        atomicAdd(&d_moe_acc[(size_t)jb.tok_id * Q4_E8V_DIM + r], acc * jb.weight);
    }
}

/* Warp-butterfly inverse H_32 dequantizer for batched prefill (M > 8 -> cuBLAS Tensor Cores).
 * Grid: (rows * (cols / 32) + 3) / 4, Block: 128 (4 warps, 1 warp = 32 weights!) */
__global__ void kernel_dequant_e8v_to_bf16(
    const uint8_t* __restrict__ qs,
    const uint16_t* __restrict__ d,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols
) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n32_per_row = cols >> 5;
    int total_32 = rows * n32_per_row;
    if (warp >= total_32) return;

    int r   = warp / n32_per_row;
    int g32 = warp % n32_per_row;
    int g64 = g32 >> 1;
    int s   = lane >> 3; /* sub-block 0..3 */
    int k   = lane & 7;  /* coord 0..7 */

    const size_t row_qs_stride = (size_t)(cols >> 3) * 3u;
    const uint8_t* p3 = qs + (size_t)r * row_qs_stride + (size_t)g32 * 12u + (size_t)s * 3u;
    uint32_t u24 = (uint32_t)__ldg(p3 + 0) | ((uint32_t)__ldg(p3 + 1) << 8) | ((uint32_t)__ldg(p3 + 2) << 16);
    int32_t u03, u47; int hb;
    q4_e8v_unpack24_to_u8x4(u24, &u03, &u47, &hb);
    int32_t word = (k < 4) ? u03 : u47;
    int uq = (word >> ((k & 3) * 8)) & 0xFF;
    float sw = __half2float(__ushort_as_half(__ldg(d + (size_t)r * (size_t)(cols >> 6) + g64)));
    float hv = ((float)uq + (hb ? -3.5f : -4.0f)) * sw;
    float wv = q4_warp_fwht32(hv, lane);
    out[(size_t)r * (size_t)cols + ((size_t)g32 << 5) + lane] = __float2bfloat16(wv);
}

/* Wave Q1+Q4: Device-Driven 100%-GPU H32-E8V __dp4a() Draft Gate+Up+SwiGLU (0 CPU syncs!) */
__global__ void __launch_bounds__(128, 4) kernel_gemv_draft_multi_e8v_dp4a_gate_up_swiglu(
    const Q4E8vActGrp32* __restrict__ d_x_e8v,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    const int32_t* __restrict__ d_pick_slots,
    const int32_t* __restrict__ d_pick_cnt,
    __nv_bfloat16* __restrict__ d_act_out
) {
    int i_exp = blockIdx.y;
    if (i_exp >= *d_pick_cnt) return;
    int slot = d_pick_slots[i_exp];

    __shared__ Q4E8vActGrp32 sx[Q4_E8V_DIM >> 5]; /* 4,096 B */
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(d_x_e8v);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sx);
    constexpr int kWords = (int)(sizeof(sx) / sizeof(uint32_t));
    for (int i = threadIdx.x; i < kWords; i += blockDim.x) {
        dst_u32[i] = __ldg(src_u32 + i);
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= (int)Q4_E8V_INTER) return;

    const uint8_t*  exp_base = d_vram_slab + (size_t)slot * slab_stride;
    const uint8_t*  qs_gu    = exp_base + Q4_E8V_GU_QS_OFF;
    const uint16_t* d_gu     = reinterpret_cast<const uint16_t*>(exp_base + Q4_E8V_GU_D_OFF);
    const size_t row_qs_stride = (Q4_E8V_DIM >> 3) * 3u;
    const size_t row_d_stride  = Q4_E8V_DIM >> 6;
    float g_val = dot_e8v_row_warp_dp4a(qs_gu + (size_t)j * row_qs_stride,
                                        d_gu  + (size_t)j * row_d_stride, sx, (int)Q4_E8V_DIM, lane);
    float u_val = dot_e8v_row_warp_dp4a(qs_gu + (size_t)(j + (int)Q4_E8V_INTER) * row_qs_stride,
                                        d_gu  + (size_t)(j + (int)Q4_E8V_INTER) * row_d_stride, sx, (int)Q4_E8V_DIM, lane);
    if (lane == 0) {
        float silu_g = g_val / (1.0f + expf(-g_val));
        d_act_out[(size_t)i_exp * Q4_E8V_INTER + j] = __float2bfloat16(silu_g * u_val);
    }
}

/* Wave Q1+Q4: Device-Driven 100%-GPU H32-E8V __dp4a() Draft Down+Scatter (0 CPU syncs!) */
__global__ void __launch_bounds__(128, 4) kernel_gemv_draft_multi_e8v_dp4a_down_scatter(
    const __nv_bfloat16* __restrict__ d_act_in,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    const int32_t* __restrict__ d_pick_slots,
    const float* __restrict__ d_pick_wts,
    const int32_t* __restrict__ d_pick_cnt,
    float* __restrict__ d_moe_acc
) {
    int i_exp = blockIdx.y;
    if (i_exp >= *d_pick_cnt) return;
    int slot = d_pick_slots[i_exp];
    float wt = d_pick_wts[i_exp];

    const __nv_bfloat16* a_row = d_act_in + (size_t)i_exp * Q4_E8V_INTER;
    __shared__ Q4E8vActGrp32 sx[Q4_E8V_INTER >> 5]; /* 1,024 B */

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int g = warp; g < (int)(Q4_E8V_INTER >> 5); g += 4) {
        float v = __bfloat162float(__ldg(a_row + (g << 5) + lane));
        v = q4_warp_fwht32(v, lane);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
            if (other > amax) amax = other;
        }
        float sc  = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q = __float2int_rn(v * inv);
        if (q < -127) q = -127; else if (q > 127) q = 127;
        int s8 = q;
        s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 2);
        s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 4);

        int base = (lane & 7) << 2;
        int q0 = __shfl_sync(0xFFFFFFFFu, q, base + 0);
        int q1 = __shfl_sync(0xFFFFFFFFu, q, base + 1);
        int q2 = __shfl_sync(0xFFFFFFFFu, q, base + 2);
        int q3 = __shfl_sync(0xFFFFFFFFu, q, base + 3);
        int s8_0 = __shfl_sync(0xFFFFFFFFu, s8, (lane & 3) << 3);
        if (lane < 8) sx[g].q_i32[lane] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        if (lane < 4) sx[g].sum_sub[lane] = s8_0;
        if (lane == 0) sx[g].scale = sc;
    }
    __syncthreads();

    int r = blockIdx.x * 4 + warp;
    if (r >= (int)Q4_E8V_DIM) return;

    const uint8_t*  exp_base = d_vram_slab + (size_t)slot * slab_stride;
    const uint8_t*  qs_dn    = exp_base + Q4_E8V_DN_QS_OFF;
    const uint16_t* d_dn     = reinterpret_cast<const uint16_t*>(exp_base + Q4_E8V_DN_D_OFF);
    const size_t row_qs_stride = (Q4_E8V_INTER >> 3) * 3u;
    const size_t row_d_stride  = Q4_E8V_INTER >> 6;
    float acc = dot_e8v_row_warp_dp4a(qs_dn + (size_t)r * row_qs_stride,
                                      d_dn  + (size_t)r * row_d_stride, sx, (int)Q4_E8V_INTER, lane);
    if (lane == 0) {
        atomicAdd(&d_moe_acc[r], acc * wt);
    }
}

#endif /* QWEN4_Q1_E8V_KERNELS_CUH */

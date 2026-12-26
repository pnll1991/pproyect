#ifndef QWEN4_Q2_GROUPED_DP4A_CUH
#define QWEN4_Q2_GROUPED_DP4A_CUH

/*
 * qwen4_q2_grouped_dp4a.cuh — Wave Q2: 1-Launch-Per-Layer Grouped `__dp4a()` Q4_0 MoE
 * Mega-Kernels + Zero-cudaMemset Fused Combine for Qwen4-35B-A3B (`sm_75` / `sm_86`).
 *
 * Pure-Softspace invariants:
 *   - Strictly zero C++ STL (Clause 6), zero hot LUTs (AP-4), zero sm_75 LDGSTS,
 *     zero FMA (`--fmad=false`), 0 B GPU local stack / register spills.
 *   - Exact 16 B POD descriptor (`Q4GroupedJob16`) uploaded ONCE per layer (<= 2 KiB <= 16 KiB L1d).
 *   - De-interleaved int8 group-32 activation layout (`lo[16], hi[16]`) matching CPU AVX2
 *     `_mm256_maddubs_epi16` bit-for-bit:
 *       sum_{i=0..31} (q_i - 8) * x_i = sum(q_i * x_i) - 8 * sum(x_i)
 *   - Fused `kernel_moe_combine_shared_and_zero` resets `d_moe_acc` in-place after reading,
 *     eliminating all 40 hot `cudaMemsetAsync` calls per token.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>

#define Q4_Q2G_DIM         2048
#define Q4_Q2G_INTER       512
#define Q4_Q2G_MAX_JOBS    256
#define Q4_Q2G_MAX_TOK     16

/* Exact 16 B grouped expert execution job (128 * 16 B = 2,048 B <= 16 KiB L1d) */
typedef struct {
    int32_t  slot;    /* VRAM LRU slot index */
    int32_t  tok_id;  /* token index in [0..T-1] */
    float    weight;  /* normalized router weight */
    uint32_t flags;   /* bit 0: 0=Q4_0, 1=H32-E8V+pbit; bit 1: n3a_skip */
} Q4GroupedJob16;

static_assert(sizeof(Q4GroupedJob16) == 16u, "AP-2: Q4GroupedJob16 must be exact 16 B");

/* Exact 40 B de-interleaved int8 activation group matching Q4_0 32-element blocks
 * (lo[16] holds even indices 0,2,..,30; hi[16] holds odd indices 1,3,..,31). */
typedef struct __align__(16) {
    int32_t lo_i32[4]; /* 16 int8s for low nibbles */
    int32_t hi_i32[4]; /* 16 int8s for high nibbles */
    float   scale;
    int32_t sum_q;
    int32_t pad[2];    /* exact 48 B (16 B aligned for coalesced loads) */
} Q4GpuActGrp32;

static_assert(sizeof(Q4GpuActGrp32) == 48u, "AP-2: Q4GpuActGrp32 must be exact 48 B");

/* Quantize BF16 d_x [T, K] into de-interleaved Q4GpuActGrp32 [T, K/32] ONCE per layer.
 * Grid: dim3(K / 32, T), Block: 32 (1 warp = 1 group of 32 activations -> 0 shared mem!). */
__global__ void kernel_q4_quantize_x_g32_dp4a(
    const __nv_bfloat16* __restrict__ d_x,
    Q4GpuActGrp32* __restrict__ d_out,
    int K
) {
    int g    = blockIdx.x;
    int tok  = blockIdx.y;
    int lane = threadIdx.x; /* 0..31 */
    int ngrps = K >> 5;
    if (g >= ngrps) return;

    const __nv_bfloat16* xp = d_x + (size_t)tok * (size_t)K + ((size_t)g << 5);
    float v = __bfloat162float(__ldg(xp + lane));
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

    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }

    /* Pack 4 even-index lanes into lo_i32[0..3] and 4 odd-index lanes into hi_i32[0..3]
     * using pure warp shuffles (ALL 32 lanes participate in __shfl_sync -> zero sm_86 deadlock!). */
    int base_lane = (lane & 3) << 3; /* 0, 8, 16, 24 */
    int is_hi = (lane >> 2) & 1;     /* lanes 0..3 -> lo_i32[0..3], lanes 4..7 -> hi_i32[0..3] */
    int q0 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 0 + is_hi);
    int q1 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 2 + is_hi);
    int q2 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 4 + is_hi);
    int q3 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 6 + is_hi);
    if (lane < 8) {
        int packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        Q4GpuActGrp32* dst = &d_out[(size_t)tok * (size_t)ngrps + g];
        if (!is_hi) dst->lo_i32[lane & 3] = packed;
        else        dst->hi_i32[lane & 3] = packed;
        if (lane == 0) {
            dst->scale = sc;
            dst->sum_q = sq;
        }
    }
}

/* Warp-level Q4_0 __dp4a() dot product over K=2048 (64 groups) or K=512 (16 groups).
 * 100% coalesced uint4/uint2 loads, 0 LUTs, 0 FMA, 0 B stack! */
__device__ __forceinline__ float dot_q4_0_row_warp_dp4a(
    const uint8_t* __restrict__ qs_row,
    const uint16_t* __restrict__ d_row,
    const Q4GpuActGrp32* __restrict__ sx_grps,
    int K, int lane
) {
    const int ngrps = K >> 5;
    float acc = 0.0f;
    if (ngrps == 64) {
        /* K = 2048: each of 32 lanes handles 2 groups (g = lane and g = lane + 32) */
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int g = lane + (pass << 5);
            const uint4 p16 = __ldg(reinterpret_cast<const uint4*>(qs_row + ((size_t)g << 4)));
            const Q4GpuActGrp32* xg = &sx_grps[g];
            int cdot = 0;
            uint32_t u0 = p16.x;
            cdot = __dp4a((int)(u0 & 0x0F0F0F0Fu),        xg->lo_i32[0], cdot);
            cdot = __dp4a((int)((u0 >> 4) & 0x0F0F0F0Fu), xg->hi_i32[0], cdot);
            uint32_t u1 = p16.y;
            cdot = __dp4a((int)(u1 & 0x0F0F0F0Fu),        xg->lo_i32[1], cdot);
            cdot = __dp4a((int)((u1 >> 4) & 0x0F0F0F0Fu), xg->hi_i32[1], cdot);
            uint32_t u2 = p16.z;
            cdot = __dp4a((int)(u2 & 0x0F0F0F0Fu),        xg->lo_i32[2], cdot);
            cdot = __dp4a((int)((u2 >> 4) & 0x0F0F0F0Fu), xg->hi_i32[2], cdot);
            uint32_t u3 = p16.w;
            cdot = __dp4a((int)(u3 & 0x0F0F0F0Fu),        xg->lo_i32[3], cdot);
            cdot = __dp4a((int)((u3 >> 4) & 0x0F0F0F0Fu), xg->hi_i32[3], cdot);
            int dot = cdot - (xg->sum_q << 3);
            float sc = __half2float(__ushort_as_half(__ldg(d_row + g))) * xg->scale;
            acc += (float)dot * sc;
        }
    } else {
        /* K = 512 (16 groups): 2 lanes per group (sub = lane & 1 handles 8 bytes = 16 weights) */
        int g   = lane >> 1;
        int sub = lane & 1;
        const uint2 p8 = __ldg(reinterpret_cast<const uint2*>(qs_row + ((size_t)g << 4) + ((size_t)sub << 3)));
        const Q4GpuActGrp32* xg = &sx_grps[g];
        int cdot = 0;
        int idx0 = sub << 1;
        uint32_t u0 = p8.x;
        cdot = __dp4a((int)(u0 & 0x0F0F0F0Fu),        xg->lo_i32[idx0 + 0], cdot);
        cdot = __dp4a((int)((u0 >> 4) & 0x0F0F0F0Fu), xg->hi_i32[idx0 + 0], cdot);
        uint32_t u1 = p8.y;
        cdot = __dp4a((int)(u1 & 0x0F0F0F0Fu),        xg->lo_i32[idx0 + 1], cdot);
        cdot = __dp4a((int)((u1 >> 4) & 0x0F0F0F0Fu), xg->hi_i32[idx0 + 1], cdot);
        cdot += __shfl_xor_sync(0xFFFFFFFFu, cdot, 1);
        if (sub == 0) {
            int dot = cdot - (xg->sum_q << 3);
            float sc = __half2float(__ushort_as_half(__ldg(d_row + g))) * xg->scale;
            acc = (float)dot * sc;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

/* 1-Launch-Per-Layer Grouped Q4_0 __dp4a() Gate+Up+SwiGLU Mega-Kernel
 * Grid: dim3(Q4_Q2G_INTER / 4, n_jobs), Block: 128 (4 warps/CTA, 3 KiB shared mem -> 100% occupancy!) */
__global__ void __launch_bounds__(128, 4) kernel_qwen4_grouped_q40_dp4a_gate_up_swiglu(
    const Q4GpuActGrp32* __restrict__ d_x_grps,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    size_t gu_qs_off,
    size_t gu_d_off,
    const Q4GroupedJob16* __restrict__ d_jobs,
    int n_jobs,
    __nv_bfloat16* __restrict__ d_act_out
) {
    int job_idx = blockIdx.y;
    if (job_idx >= n_jobs) return;
    Q4GroupedJob16 jb = d_jobs[job_idx];
    if ((jb.flags & 3u) != 0u) return; /* only Q4_0 active jobs */

    const Q4GpuActGrp32* x_src = d_x_grps + (size_t)jb.tok_id * (Q4_Q2G_DIM >> 5);
    __shared__ Q4GpuActGrp32 sx[Q4_Q2G_DIM >> 5]; /* 64 * 48 B = 3,072 B */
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
    if (j >= Q4_Q2G_INTER) return;

    const uint8_t*  exp_base = d_vram_slab + (size_t)jb.slot * slab_stride;
    const uint8_t*  qs_gu    = exp_base + gu_qs_off;
    const uint16_t* d_gu     = reinterpret_cast<const uint16_t*>(exp_base + gu_d_off);

    const size_t row_qs_stride = Q4_Q2G_DIM >> 1;
    const size_t row_d_stride  = Q4_Q2G_DIM >> 5;
    float g_val = dot_q4_0_row_warp_dp4a(qs_gu + (size_t)j * row_qs_stride,
                                         d_gu  + (size_t)j * row_d_stride, sx, Q4_Q2G_DIM, lane);
    float u_val = dot_q4_0_row_warp_dp4a(qs_gu + (size_t)(j + Q4_Q2G_INTER) * row_qs_stride,
                                         d_gu  + (size_t)(j + Q4_Q2G_INTER) * row_d_stride, sx, Q4_Q2G_DIM, lane);
    if (lane == 0) {
        float silu_g = g_val / (1.0f + expf(-g_val));
        d_act_out[(size_t)job_idx * Q4_Q2G_INTER + j] = __float2bfloat16(silu_g * u_val);
    }
}

/* 1-Launch-Per-Layer Grouped Q4_0 __dp4a() Down+Scatter Mega-Kernel
 * Quantizes per-job 512-dim SwiGLU activation directly in shared memory (768 B -> 100% occupancy!).
 * Grid: dim3(Q4_Q2G_DIM / 4, n_jobs), Block: 128 */
__global__ void __launch_bounds__(128, 4) kernel_qwen4_grouped_q40_dp4a_down_scatter(
    const __nv_bfloat16* __restrict__ d_act_in,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    size_t dn_qs_off,
    size_t dn_d_off,
    const Q4GroupedJob16* __restrict__ d_jobs,
    int n_jobs,
    float* __restrict__ d_moe_acc
) {
    int job_idx = blockIdx.y;
    if (job_idx >= n_jobs) return;
    Q4GroupedJob16 jb = d_jobs[job_idx];
    if ((jb.flags & 3u) != 0u) return;

    const __nv_bfloat16* a_row = d_act_in + (size_t)job_idx * Q4_Q2G_INTER;
    __shared__ Q4GpuActGrp32 sx[Q4_Q2G_INTER >> 5]; /* 16 * 48 B = 768 B */

    /* Quantize 16 groups of 32 BF16 activations cooperatively using all 4 warps (4 groups/warp!) */
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int g = warp; g < (Q4_Q2G_INTER >> 5); g += 4) {
        float v = __bfloat162float(__ldg(a_row + (g << 5) + lane));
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
        int sq = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
        int base_lane = (lane & 3) << 3;
        int is_hi = (lane >> 2) & 1;
        int q0 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 0 + is_hi);
        int q1 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 2 + is_hi);
        int q2 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 4 + is_hi);
        int q3 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 6 + is_hi);
        if (lane < 8) {
            int packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            if (!is_hi) sx[g].lo_i32[lane & 3] = packed;
            else        sx[g].hi_i32[lane & 3] = packed;
            if (lane == 0) {
                sx[g].scale = sc;
                sx[g].sum_q = sq;
            }
        }
    }
    __syncthreads();

    int r = blockIdx.x * 4 + warp;
    if (r >= Q4_Q2G_DIM) return;

    const uint8_t*  exp_base = d_vram_slab + (size_t)jb.slot * slab_stride;
    const uint8_t*  qs_dn    = exp_base + dn_qs_off;
    const uint16_t* d_dn     = reinterpret_cast<const uint16_t*>(exp_base + dn_d_off);

    const size_t row_qs_stride = Q4_Q2G_INTER >> 1;
    const size_t row_d_stride  = Q4_Q2G_INTER >> 5;
    float acc = dot_q4_0_row_warp_dp4a(qs_dn + (size_t)r * row_qs_stride,
                                       d_dn  + (size_t)r * row_d_stride, sx, Q4_Q2G_INTER, lane);
    if (lane == 0) {
        atomicAdd(&d_moe_acc[(size_t)jb.tok_id * Q4_Q2G_DIM + r], acc * jb.weight);
    }
}

/* Fused Shared-Expert Combine + Zero-in-Place (eliminates all 40 hot cudaMemsetAsync calls!) */
__global__ void kernel_moe_combine_shared_and_zero(
    float* __restrict__ moe_acc,
    const __nv_bfloat16* __restrict__ sh_out,
    const __nv_bfloat16* __restrict__ sh_gate,
    __nv_bfloat16* __restrict__ out,
    int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    float gv = __bfloat162float(sh_gate[t]);
    float g  = 1.0f / (1.0f + expf(-gv));
    float v  = moe_acc[idx] + g * __bfloat162float(sh_out[idx]);
    moe_acc[idx] = 0.0f; /* O(0) reset for next layer -> 0 hot cudaMemsetAsync! */
    out[idx] = __float2bfloat16(v);
}

/* Wave Q4/Q2: Device-Driven 100%-GPU Q4_0 __dp4a() Draft Gate+Up+SwiGLU (0 CPU syncs, 0 B stack!)
 * Grid: dim3(Q4_Q2G_INTER / 4, 8), Block: 128 */
__global__ void __launch_bounds__(128, 4) kernel_gemv_draft_multi_q40_dp4a_gate_up_swiglu(
    const Q4GpuActGrp32* __restrict__ d_x_grps,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    size_t gu_qs_off,
    size_t gu_d_off,
    const int32_t* __restrict__ d_pick_slots,
    const int32_t* __restrict__ d_pick_cnt,
    __nv_bfloat16* __restrict__ d_act_out
) {
    int i_exp = blockIdx.y;
    if (i_exp >= *d_pick_cnt) return;
    int slot = d_pick_slots[i_exp];

    __shared__ Q4GpuActGrp32 sx[Q4_Q2G_DIM >> 5]; /* 3,072 B */
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(d_x_grps);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sx);
    constexpr int kWords = (int)(sizeof(sx) / sizeof(uint32_t));
    for (int i = threadIdx.x; i < kWords; i += blockDim.x) {
        dst_u32[i] = __ldg(src_u32 + i);
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= Q4_Q2G_INTER) return;

    const uint8_t*  exp_base = d_vram_slab + (size_t)slot * slab_stride;
    const uint8_t*  qs_gu    = exp_base + gu_qs_off;
    const uint16_t* d_gu     = reinterpret_cast<const uint16_t*>(exp_base + gu_d_off);
    const size_t row_qs_stride = Q4_Q2G_DIM >> 1;
    const size_t row_d_stride  = Q4_Q2G_DIM >> 5;
    float g_val = dot_q4_0_row_warp_dp4a(qs_gu + (size_t)j * row_qs_stride,
                                         d_gu  + (size_t)j * row_d_stride, sx, Q4_Q2G_DIM, lane);
    float u_val = dot_q4_0_row_warp_dp4a(qs_gu + (size_t)(j + Q4_Q2G_INTER) * row_qs_stride,
                                         d_gu  + (size_t)(j + Q4_Q2G_INTER) * row_d_stride, sx, Q4_Q2G_DIM, lane);
    if (lane == 0) {
        float silu_g = g_val / (1.0f + expf(-g_val));
        d_act_out[(size_t)i_exp * Q4_Q2G_INTER + j] = __float2bfloat16(silu_g * u_val);
    }
}

/* Wave Q4/Q2: Device-Driven 100%-GPU Q4_0 __dp4a() Draft Down+Scatter (0 CPU syncs, 0 B stack!)
 * Grid: dim3(Q4_Q2G_DIM / 4, 8), Block: 128 */
__global__ void __launch_bounds__(128, 4) kernel_gemv_draft_multi_q40_dp4a_down_scatter(
    const __nv_bfloat16* __restrict__ d_act_in,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    size_t dn_qs_off,
    size_t dn_d_off,
    const int32_t* __restrict__ d_pick_slots,
    const float* __restrict__ d_pick_wts,
    const int32_t* __restrict__ d_pick_cnt,
    float* __restrict__ d_moe_acc
) {
    int i_exp = blockIdx.y;
    if (i_exp >= *d_pick_cnt) return;
    int slot = d_pick_slots[i_exp];
    float wt = d_pick_wts[i_exp];

    const __nv_bfloat16* a_row = d_act_in + (size_t)i_exp * Q4_Q2G_INTER;
    __shared__ Q4GpuActGrp32 sx[Q4_Q2G_INTER >> 5]; /* 768 B */

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int g = warp; g < (Q4_Q2G_INTER >> 5); g += 4) {
        float v = __bfloat162float(__ldg(a_row + (g << 5) + lane));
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
        int sq = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
        int base_lane = (lane & 3) << 3;
        int is_hi = (lane >> 2) & 1;
        int q0 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 0 + is_hi);
        int q1 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 2 + is_hi);
        int q2 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 4 + is_hi);
        int q3 = __shfl_sync(0xFFFFFFFFu, q, base_lane + 6 + is_hi);
        if (lane < 8) {
            int packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            if (!is_hi) sx[g].lo_i32[lane & 3] = packed;
            else        sx[g].hi_i32[lane & 3] = packed;
            if (lane == 0) {
                sx[g].scale = sc;
                sx[g].sum_q = sq;
            }
        }
    }
    __syncthreads();

    int r = blockIdx.x * 4 + warp;
    if (r >= Q4_Q2G_DIM) return;

    const uint8_t*  exp_base = d_vram_slab + (size_t)slot * slab_stride;
    const uint8_t*  qs_dn    = exp_base + dn_qs_off;
    const uint16_t* d_dn     = reinterpret_cast<const uint16_t*>(exp_base + dn_d_off);
    const size_t row_qs_stride = Q4_Q2G_INTER >> 1;
    const size_t row_d_stride  = Q4_Q2G_INTER >> 5;
    float acc = dot_q4_0_row_warp_dp4a(qs_dn + (size_t)r * row_qs_stride,
                                       d_dn  + (size_t)r * row_d_stride, sx, Q4_Q2G_INTER, lane);
    if (lane == 0) {
        atomicAdd(&d_moe_acc[r], acc * wt);
    }
}

/* Wave Q4/Q2: __dp4a() VRAM-Resident Q4_0 Draft Shortlist lm_head (98,816 rows, 3 KiB smem -> 100% occ!)
 * Grid: dim3((vn + 3) / 4, 1), Block: 128 */
__global__ void __launch_bounds__(128, 4) kernel_gemv_q4_0_lmhead_draft_dp4a(
    const Q4GpuActGrp32* __restrict__ d_x_grps,
    const uint8_t* __restrict__ qs_draft,
    const uint16_t* __restrict__ d_draft,
    float* __restrict__ d_draft_logits,
    int vn
) {
    __shared__ Q4GpuActGrp32 sx[Q4_Q2G_DIM >> 5]; /* 3,072 B */
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(d_x_grps);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sx);
    constexpr int kWords = (int)(sizeof(sx) / sizeof(uint32_t));
    for (int i = threadIdx.x; i < kWords; i += blockDim.x) {
        dst_u32[i] = __ldg(src_u32 + i);
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= vn) return;

    float acc = dot_q4_0_row_warp_dp4a(qs_draft + (size_t)r * (Q4_Q2G_DIM >> 1),
                                       d_draft  + (size_t)r * (Q4_Q2G_DIM >> 5),
                                       sx, Q4_Q2G_DIM, lane);
    if (lane == 0) {
        d_draft_logits[r] = acc;
    }
}

#endif /* QWEN4_Q2_GROUPED_DP4A_CUH */

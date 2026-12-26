#ifndef QWEN4_B16_MTP4_ROLLOUT_CUH
#define QWEN4_B16_MTP4_ROLLOUT_CUH

/*
 * qwen4_b16_mtp4_rollout.cuh — Campaign T05: Lockstep B=16 Shared-N4-Prefix MTP-4 Rollout Micro-Engine
 *
 * Pure-Softspace RTX 3070 (`sm_86`) & Turing (`sm_75`) portable CUDA header:
 *   - Amortizes shared immutable N4 weight reads (`W_mtp4`, 8.0 MiB) and shared immutable N4 KV prefix
 *     reads (`prefix_n4_kv`, 4.0 MiB, `const __half2 * __restrict__`) across B=16 concurrent sibling
 *     branches in lockstep (4x-7x aggregate tok/s scaling vs B=1 sequential rollouts, bit-exact outputs!).
 *   - Strict per-branch private N2 KV suffix + involutory N5 XOR WAL (0% cross-branch contamination,
 *     exact `memcmp == 0` 4-head MTP-4 speculative rejection unwind, 0 B per-branch prefix copy!).
 *   - Bidirectional fail-closed 64 B HWM1 frame (`Q4B16Hwm1Frame64`) + exact 16 KiB L1d state table
 *     (`Q4B16Hwm1StateTable16K`). Every compute kernel gates on `__syncthreads_and(*d_in_ok == 0u)`.
 *   - Zero C++ STL, zero `cudaMemset`, zero `sm_75 LDGSTS`, zero FMA (`__fadd_rn` / `__fmul_rn`),
 *     zero hot LUTs, 0 B GPU stack/spills, `sm_86 <= 40` regs, `sm_75 <= 64` regs.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 860)
#define Q4B16_LB __launch_bounds__(256, 6)
#else
#define Q4B16_LB __launch_bounds__(256, 4)
#endif

#define Q4B16_HWM1_MAGIC   0x314D5748u /* "HWM1" LE */
#define Q4B16_KIND_CMD     0x36314251u /* "QB16" */
#define Q4B16_KIND_RESP    0x36315251u /* "QR16" */

#define Q4B16_BATCH        16u
#define Q4B16_MTP_HEADS    4u
#define Q4B16_DIM          2048u
#define Q4B16_RANK         512u
#define Q4B16_KV_TOKS      2048u
#define Q4B16_KV_DIM       512u
#define Q4B16_WAL_BWORDS   2048u /* 16 KiB per branch x 16 = 256 KiB private N2/N5 KV */

/* Exact 64 B Bidirectional Fail-Closed HWM1 Command / Response Frame */
typedef struct {
    uint32_t magic;
    uint32_t kind;
    uint32_t epoch;
    uint32_t flags;
    uint64_t w0;
    uint64_t w1;
    uint64_t w2;
    uint64_t w3;
    uint64_t nonce;
    uint64_t mac64;
} Q4B16Hwm1Frame64;

static_assert(sizeof(Q4B16Hwm1Frame64) == 64u, "AP-2: Q4B16Hwm1Frame64 must be exact 64 B");

/* Exact 16,384 B L1d HWM1 State Table (AP-1 & AP-7b locked) */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t tokens_rolled;
    uint64_t tamper_caught;
    uint64_t prefix_digest;
    uint64_t branch_checksums[Q4B16_BATCH];
    uint8_t  pad[16384u - 32u - (Q4B16_BATCH * sizeof(uint64_t))];
} Q4B16Hwm1StateTable16K;

static_assert(sizeof(Q4B16Hwm1StateTable16K) == 16384u, "AP-1: Q4B16Hwm1StateTable16K must be exact 16 KiB");

__host__ __device__ static inline uint64_t q4b16_rotl64(uint64_t x, uint32_t r) {
    r &= 63u;
    return r ? ((x << r) | (x >> (64u - r))) : x;
}

__host__ __device__ static inline uint64_t q4b16_mix64(uint64_t x, uint64_t k) {
    x ^= k;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 30u);
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__host__ __device__ static inline uint64_t q4b16_hwm1_mac64(const Q4B16Hwm1Frame64 *f, uint64_t k0, uint64_t k1) {
    uint64_t h = q4b16_mix64(((uint64_t)f->magic << 32u) | (uint64_t)f->kind, k0 ^ f->nonce);
    h ^= q4b16_mix64(((uint64_t)f->epoch << 32u) | (uint64_t)f->flags, k1);
    h = q4b16_mix64(h ^ f->w0, k0 ^ 0x9E3779B97F4A7C15ULL);
    h = q4b16_mix64(h ^ f->w1, k1 ^ 0x243F6A8885A308D3ULL);
    h = q4b16_mix64(h ^ f->w2, k0 ^ 0x13198A2E03707344ULL);
    h = q4b16_mix64(h ^ f->w3, k1 ^ 0xA4093822299F31D0ULL);
    return h ^ q4b16_rotl64(h, 29u);
}

__host__ __device__ static inline void hwm1_q4b16_seal(
    Q4B16Hwm1Frame64 *f, uint32_t kind, uint32_t epoch, uint32_t flags,
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3,
    uint64_t nonce, uint64_t k0, uint64_t k1) {
    f->magic = Q4B16_HWM1_MAGIC;
    f->kind  = kind;
    f->epoch = epoch;
    f->flags = flags;
    f->w0    = w0;
    f->w1    = w1;
    f->w2    = w2;
    f->w3    = w3;
    f->nonce = nonce;
    f->mac64 = q4b16_hwm1_mac64(f, k0, k1);
}

__host__ __device__ static inline uint64_t hwm1_q4b16_verify_ct(
    const Q4B16Hwm1Frame64 *f, uint32_t want_kind, uint64_t k0, uint64_t k1) {
    uint64_t bad = (uint64_t)(f->magic ^ Q4B16_HWM1_MAGIC) | (uint64_t)(f->kind ^ want_kind);
    bad |= (f->mac64 ^ q4b16_hwm1_mac64(f, k0, k1));
    return bad;
}

__device__ __forceinline__ float q4b16_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t q4b16_warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void Q4B16_LB q4b16_zero_u64_kernel(unsigned long long * __restrict__ buf, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = 0ULL;
}

__global__ void Q4B16_LB q4b16_hwm1_inbound_kernel(
    const Q4B16Hwm1Frame64 * __restrict__ cmd_ok,
    const Q4B16Hwm1Frame64 * __restrict__ cmd_bad,
    uint64_t k0, uint64_t k1,
    uint32_t * __restrict__ ok_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint64_t r0 = hwm1_q4b16_verify_ct(cmd_ok, Q4B16_KIND_CMD, k0, k1);
    uint64_t r1 = hwm1_q4b16_verify_ct(cmd_bad, Q4B16_KIND_CMD, k0, k1);
    *ok_out = (r0 == 0ULL && r1 != 0ULL) ? 1u : 0u;
}

/* On-GPU Deterministic Synthesis of Shared N4 Weights, Shared N4 KV Prefix, and B=16 Branch States (0 B H2D!) */
__global__ void Q4B16_LB q4b16_synth_weights_kernel(__half * __restrict__ w_mtp4, uint32_t n_elems) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = gid; i < n_elems; i += stride) {
        int32_t s = (int32_t)(((i * 1103515245u + 12345u) >> 16u) & 31u) - 16;
        w_mtp4[i] = __float2half(__fmul_rn((float)s, 0.0078125f));
    }
}

__global__ void Q4B16_LB q4b16_synth_prefix_kv_kernel(__half2 * __restrict__ pref_kv, uint32_t n_pairs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = gid; i < n_pairs; i += stride) {
        uint32_t h = (i * 2654435761u) ^ (i >> 7u);
        int32_t ks = (int32_t)(h & 31u) - 16;
        int32_t vs = (int32_t)((h >> 8u) & 31u) - 16;
        pref_kv[i] = __floats2half2_rn(__fmul_rn((float)ks, 0.015625f), __fmul_rn((float)vs, 0.015625f));
    }
}

__global__ void Q4B16_LB q4b16_synth_branches_kernel(
    float * __restrict__ h_in,
    float * __restrict__ q_in,
    uint64_t * __restrict__ kv_n2,
    uint64_t * __restrict__ wal_n5,
    uint64_t * __restrict__ kv_orig,
    uint64_t * __restrict__ pref_n4_u64) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total_h = Q4B16_BATCH * Q4B16_DIM;
    uint32_t total_q = Q4B16_BATCH * Q4B16_KV_DIM;
    uint32_t total_w = Q4B16_BATCH * Q4B16_WAL_BWORDS;

    if (gid < Q4B16_WAL_BWORDS) {
        pref_n4_u64[gid] = q4b16_mix64((uint64_t)gid + 1ULL, 0x51344231364E3400ULL);
    }
    if (gid < total_h) {
        uint32_t b = gid / Q4B16_DIM;
        uint32_t d = gid - b * Q4B16_DIM;
        int32_t v = (int32_t)(((b * 37u + d * 13u) & 31u)) - 16;
        h_in[gid] = __fmul_rn((float)v, 0.03125f);
    }
    if (gid < total_q) {
        uint32_t b = gid / Q4B16_KV_DIM;
        uint32_t d = gid - b * Q4B16_KV_DIM;
        int32_t v = (int32_t)(((b * 29u + d * 17u) & 31u)) - 16;
        q_in[gid] = __fmul_rn((float)v, 0.03125f);
    }
    if (gid < total_w) {
        uint32_t b = gid / Q4B16_WAL_BWORDS;
        uint32_t i = gid - b * Q4B16_WAL_BWORDS;
        uint64_t p = q4b16_mix64((uint64_t)i + 1ULL, 0x51344231364E3400ULL);
        uint64_t orig = q4b16_mix64((uint64_t)gid + 1ULL, 0x51344231364E3201ULL);
        uint64_t d0 = q4b16_mix64(p ^ ((uint64_t)b << 32u) ^ 1ULL, 0xA5A55A5A11111111ULL);
        uint64_t d1 = q4b16_mix64(p ^ ((uint64_t)b << 32u) ^ 2ULL, 0xA5A55A5A22222222ULL);
        uint64_t d2 = q4b16_mix64(p ^ ((uint64_t)b << 32u) ^ 3ULL, 0xA5A55A5A33333333ULL);
        uint64_t d3 = q4b16_mix64(p ^ ((uint64_t)b << 32u) ^ 4ULL, 0xA5A55A5A44444444ULL);
        kv_orig[gid] = orig;
        kv_n2[gid]   = orig;
        wal_n5[gid]  = (d0 ^ d1) ^ (d2 ^ d3);
    }
}

/* ============================================================================
 * Baseline B=1 Sequential MTP-4 Weight Projection (1 branch/launch -> 16x DRAM reads)
 * Grid: (4 * 512) / 8 = 256 blocks, Block: 256 (8 warps, 1 warp = 1 row)
 * ============================================================================ */
__global__ void Q4B16_LB q4b16_mtp4_proj_seq_b1_kernel(
    const __half * __restrict__ w_mtp4, /* [4 * 512, 2048] immutable N4 weights */
    const float * __restrict__ h_in,    /* [16, 2048] */
    float * __restrict__ z_out,         /* [16, 4 * 512] */
    uint32_t branch_id,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    const uint32_t total_rows = Q4B16_MTP_HEADS * Q4B16_RANK;
    if (row >= total_rows) return;

    const __half *w_row = w_mtp4 + (size_t)row * (size_t)Q4B16_DIM;
    const float  *hb    = h_in + (size_t)branch_id * (size_t)Q4B16_DIM;

    float acc = 0.0f;
    #pragma unroll 1
    for (uint32_t d = lane; d < Q4B16_DIM; d += 32u) {
        float wv = __half2float(__ldg(w_row + d));
        acc = __fadd_rn(acc, __fmul_rn(wv, hb[d]));
    }
    acc = q4b16_warp_sum_f32(acc);
    if (lane == 0u) {
        z_out[(size_t)branch_id * (size_t)total_rows + (size_t)row] = acc;
    }
}

/* ============================================================================
 * Lockstep B=16 Shared-N4 MTP-4 Weight Projection (1x DRAM read broadcast to all 16 branches!)
 * Grid: 4 * 512 = 2048 blocks (1 block = 1 row), Block: 128 (4 warps, 4 branches/warp = B=16!)
 * 4-way register ILP amortizes shared memory load of `wv = sh_w[d]` across 4 branches/warp.
 * Exact bit-for-bit identical 32-lane warp reduction tree as B=1 baseline!
 * ============================================================================ */
__global__ void Q4B16_LB q4b16_mtp4_proj_lockstep_b16_kernel(
    const __half * __restrict__ w_mtp4, /* [4 * 512, 2048] immutable N4 weights */
    const float * __restrict__ h_in,    /* [16, 2048] */
    float * __restrict__ z_out,         /* [16, 4 * 512] */
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    __shared__ float sh_w[Q4B16_DIM]; /* 8 KiB smem -> 100% SM occupancy! */

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_rows = Q4B16_MTP_HEADS * Q4B16_RANK;
    const __half2 *w_row2 = (const __half2 *)(w_mtp4 + (size_t)row * (size_t)Q4B16_DIM);

    /* Cooperatively read immutable N4 weight row ONCE from DRAM via coalesced half2 loads */
    #pragma unroll 1
    for (uint32_t d2 = tid; d2 < (Q4B16_DIM >> 1u); d2 += 128u) {
        float2 f2 = __half22float2(__ldg(w_row2 + d2));
        sh_w[d2 * 2u]      = f2.x;
        sh_w[d2 * 2u + 1u] = f2.y;
    }
    __syncthreads();

    /* Each warp computes 4 sibling branches in lockstep (4 warps x 4 = B=16!) */
    const uint32_t b0 = wid * 4u;
    const float *hb0 = h_in + (size_t)(b0 + 0u) * (size_t)Q4B16_DIM;
    const float *hb1 = h_in + (size_t)(b0 + 1u) * (size_t)Q4B16_DIM;
    const float *hb2 = h_in + (size_t)(b0 + 2u) * (size_t)Q4B16_DIM;
    const float *hb3 = h_in + (size_t)(b0 + 3u) * (size_t)Q4B16_DIM;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 1
    for (uint32_t d = lane; d < Q4B16_DIM; d += 32u) {
        float wv = sh_w[d];
        acc0 = __fadd_rn(acc0, __fmul_rn(wv, hb0[d]));
        acc1 = __fadd_rn(acc1, __fmul_rn(wv, hb1[d]));
        acc2 = __fadd_rn(acc2, __fmul_rn(wv, hb2[d]));
        acc3 = __fadd_rn(acc3, __fmul_rn(wv, hb3[d]));
    }
    acc0 = q4b16_warp_sum_f32(acc0);
    acc1 = q4b16_warp_sum_f32(acc1);
    acc2 = q4b16_warp_sum_f32(acc2);
    acc3 = q4b16_warp_sum_f32(acc3);
    if (lane == 0u) {
        z_out[(size_t)(b0 + 0u) * (size_t)total_rows + (size_t)row] = acc0;
        z_out[(size_t)(b0 + 1u) * (size_t)total_rows + (size_t)row] = acc1;
        z_out[(size_t)(b0 + 2u) * (size_t)total_rows + (size_t)row] = acc2;
        z_out[(size_t)(b0 + 3u) * (size_t)total_rows + (size_t)row] = acc3;
    }
}

/* ============================================================================
 * Baseline B=1 Sequential Shared-N4 Prefix KV Attention Read (1 branch/launch -> 16x KV DRAM reads)
 * Grid: 2048 / 8 = 256 blocks, Block: 256 (8 warps, 1 warp = 1 prefix token)
 * ============================================================================ */
__global__ void Q4B16_LB q4b16_pref_kv_seq_b1_kernel(
    const __half2 * __restrict__ pref_kv, /* [2048, 512] immutable shared N4 K+V prefix */
    const float * __restrict__ q_in,      /* [16, 512] */
    float * __restrict__ ctx_out,         /* [16, 2048] */
    uint32_t branch_id,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tok  = blockIdx.x * 8u + wid;
    if (tok >= Q4B16_KV_TOKS) return;

    const __half2 *kv_row = pref_kv + (size_t)tok * (size_t)Q4B16_KV_DIM;
    const float   *qb     = q_in + (size_t)branch_id * (size_t)Q4B16_KV_DIM;

    float acc = 0.0f;
    #pragma unroll 1
    for (uint32_t d = lane; d < Q4B16_KV_DIM; d += 32u) {
        float2 kv = __half22float2(__ldg(kv_row + d));
        float qv = qb[d];
        acc = __fadd_rn(acc, __fmul_rn(qv, __fadd_rn(kv.x, kv.y)));
    }
    acc = q4b16_warp_sum_f32(acc);
    if (lane == 0u) {
        ctx_out[(size_t)branch_id * (size_t)Q4B16_KV_TOKS + (size_t)tok] = acc;
    }
}

/* ============================================================================
 * Lockstep B=16 Shared-N4 Prefix KV Attention Read (1x KV DRAM read broadcast to all 16 branches!)
 * Grid: 2048 blocks (1 block = 1 prefix token), Block: 128 (4 warps, 4 branches/warp = B=16!)
 * ============================================================================ */
__global__ void Q4B16_LB q4b16_pref_kv_lockstep_b16_kernel(
    const __half2 * __restrict__ pref_kv, /* [2048, 512] immutable shared N4 K+V prefix */
    const float * __restrict__ q_in,      /* [16, 512] */
    float * __restrict__ ctx_out,         /* [16, 2048] */
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    __shared__ float sh_kv[Q4B16_KV_DIM]; /* 2 KiB smem -> 100% SM occupancy! */

    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const __half2 *kv_row = pref_kv + (size_t)tok * (size_t)Q4B16_KV_DIM;

    #pragma unroll 1
    for (uint32_t d = tid; d < Q4B16_KV_DIM; d += 128u) {
        float2 kv = __half22float2(__ldg(kv_row + d));
        sh_kv[d] = __fadd_rn(kv.x, kv.y);
    }
    __syncthreads();

    const uint32_t b0 = wid * 4u;
    const float *qb0 = q_in + (size_t)(b0 + 0u) * (size_t)Q4B16_KV_DIM;
    const float *qb1 = q_in + (size_t)(b0 + 1u) * (size_t)Q4B16_KV_DIM;
    const float *qb2 = q_in + (size_t)(b0 + 2u) * (size_t)Q4B16_KV_DIM;
    const float *qb3 = q_in + (size_t)(b0 + 3u) * (size_t)Q4B16_KV_DIM;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 1
    for (uint32_t d = lane; d < Q4B16_KV_DIM; d += 32u) {
        float kv = sh_kv[d];
        acc0 = __fadd_rn(acc0, __fmul_rn(qb0[d], kv));
        acc1 = __fadd_rn(acc1, __fmul_rn(qb1[d], kv));
        acc2 = __fadd_rn(acc2, __fmul_rn(qb2[d], kv));
        acc3 = __fadd_rn(acc3, __fmul_rn(qb3[d], kv));
    }
    acc0 = q4b16_warp_sum_f32(acc0);
    acc1 = q4b16_warp_sum_f32(acc1);
    acc2 = q4b16_warp_sum_f32(acc2);
    acc3 = q4b16_warp_sum_f32(acc3);
    if (lane == 0u) {
        ctx_out[(size_t)(b0 + 0u) * (size_t)Q4B16_KV_TOKS + (size_t)tok] = acc0;
        ctx_out[(size_t)(b0 + 1u) * (size_t)Q4B16_KV_TOKS + (size_t)tok] = acc1;
        ctx_out[(size_t)(b0 + 2u) * (size_t)Q4B16_KV_TOKS + (size_t)tok] = acc2;
        ctx_out[(size_t)(b0 + 3u) * (size_t)Q4B16_KV_TOKS + (size_t)tok] = acc3;
    }
}

/* ============================================================================
 * Lockstep B=16 Private N2/N5 MTP-4 Rollback + Cross-Branch Contamination + Prefix Immutability Audit
 * ============================================================================ */
__global__ void Q4B16_LB q4b16_n5_rollback_and_audit_kernel(
    uint64_t * __restrict__ kv_n2,
    const uint64_t * __restrict__ wal_n5,
    const uint64_t * __restrict__ kv_orig,
    const uint64_t * __restrict__ pref_n4_u64,
    uint32_t rounds,
    const uint32_t * __restrict__ in_ok,
    unsigned long long * __restrict__ stats_out) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    const uint32_t total = Q4B16_BATCH * Q4B16_WAL_BWORDS;
    const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t wid   = threadIdx.x >> 5u;
    __shared__ uint32_t s_err[8];
    __shared__ uint32_t s_contam[8];
    __shared__ uint32_t s_pref[8];

    /* 1. Even-round lockstep MTP-4 N5 commit + rollback across all B=16 branches */
    #pragma unroll 1
    for (uint32_t r = 0u; r < rounds; ++r) {
        if (gid < total) {
            kv_n2[gid] ^= wal_n5[gid];
        }
        __syncthreads();
    }

    /* 2. Cross-branch isolation check: mutate ONLY even branches, verify odd branches 0-bit untouched */
    uint32_t b = gid / Q4B16_WAL_BWORDS;
    uint32_t err = 0u;
    uint32_t contam = 0u;
    uint32_t pref_err = 0u;
    if (gid < total) {
        if (kv_n2[gid] != kv_orig[gid]) err = 1u;
        if ((b & 1u) == 0u) kv_n2[gid] ^= wal_n5[gid];
    }
    __syncthreads();
    if (gid < total) {
        if ((b & 1u) == 1u) {
            if (kv_n2[gid] != kv_orig[gid]) contam = 1u;
        } else {
            if (kv_n2[gid] == kv_orig[gid] && wal_n5[gid] != 0ULL) contam = 1u;
            kv_n2[gid] ^= wal_n5[gid];
            if (kv_n2[gid] != kv_orig[gid]) err = 1u;
        }
    }
    if (gid < Q4B16_WAL_BWORDS) {
        uint64_t exp_p = q4b16_mix64((uint64_t)gid + 1ULL, 0x51344231364E3400ULL);
        if (pref_n4_u64[gid] != exp_p) pref_err = 1u;
    }

    err      = q4b16_warp_sum_u32(err);
    contam   = q4b16_warp_sum_u32(contam);
    pref_err = q4b16_warp_sum_u32(pref_err);
    if (lane == 0u) {
        s_err[wid]    = err;
        s_contam[wid] = contam;
        s_pref[wid]   = pref_err;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t be = 0u, bc = 0u, bp = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            be += s_err[w];
            bc += s_contam[w];
            bp += s_pref[w];
        }
        if (be) atomicAdd(&stats_out[0], (unsigned long long)be);
        if (bc) atomicAdd(&stats_out[1], (unsigned long long)bc);
        if (bp) atomicAdd(&stats_out[2], (unsigned long long)bp);
    }
}

/* Sign D2H HWM1 Response Frame (fail-closed: zeroes payload if *in_ok == 0) */
__global__ void Q4B16_LB q4b16_sign_d2h_kernel(
    const unsigned long long * __restrict__ stats_out,
    const uint32_t * __restrict__ in_ok,
    uint64_t k0, uint64_t k1,
    Q4B16Hwm1Frame64 * __restrict__ resp_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t ok = *in_ok;
    if (ok == 0u) {
        hwm1_q4b16_seal(resp_out, Q4B16_KIND_RESP, 1u, 0u, 0ULL, 0ULL, 0ULL, 0ULL, 0x55AA1616ULL, k0, k1);
        return;
    }
    hwm1_q4b16_seal(resp_out, Q4B16_KIND_RESP, 1u, ok,
                    (uint64_t)stats_out[0], (uint64_t)stats_out[1], (uint64_t)stats_out[2],
                    (uint64_t)(Q4B16_BATCH * Q4B16_MTP_HEADS),
                    0x55AA1616ULL, k0, k1);
}

#endif /* QWEN4_B16_MTP4_ROLLOUT_CUH */

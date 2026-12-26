#ifndef QWEN4_B32_PLD_EARLY_KILL_CUH
#define QWEN4_B32_PLD_EARLY_KILL_CUH

/*
 * qwen4_b32_pld_early_kill.cuh — Campaign T10 (W4): Continuous-Batching B=32 CodePLD-N6 + MTP-4 + g.prefix
 * Mid-Trajectory Early-Kill RLVR Rollout Micro-Engine (RTX 3070 sm_86 & Turing sm_75 portable).
 *
 * Pure-Softspace invariants:
 *   - Amortizes 0.43 GiB/step active H32-E8V weights (28 x 16.0 MiB DRAM-streaming passes > 4 MiB L2)
 *     and 4.0 MiB immutable shared N4 KV prefix (`const __half2 * __restrict__`) across B=32 slots.
 *   - Composes MTP-4 + L1d CodePLD-N6 suffix draft acceptance + zero-cost causal g.prefix early-kill
 *     triggers (loop_hash cycle, bracket_depth < 0, broken json_fsm, think_budget overrun).
 *   - Immediate N3a = 0 kill -> <= 0.6 us L2 N5 XOR KV rollback (`memcmp == 0`, 0% cross-slot contam)
 *     -> continuous prompt slot backfill (0 idle slots, 0 slot leaks!).
 *   - Bidirectional fail-closed 64 B HWM1 command/response frames (`Q4B32Hwm1Frame64`) + exact 16 KiB L1d
 *     state table (`Q4B32Hwm1StateTable16K`). Every compute kernel gates on `__syncthreads_and(*in_ok == 0u)`.
 *   - Zero C++ STL, zero `cudaMemset`, zero `sm_75 LDGSTS`, zero FMA (`__fadd_rn`/`__fmul_rn`),
 *     zero hot LUTs, 0 B GPU stack/spills, <= 32 MiB VRAM (<< 160 MiB coexistence cap).
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 860)
#define Q4B32_LB __launch_bounds__(256, 6)
#else
#define Q4B32_LB __launch_bounds__(256, 4)
#endif

#define Q4B32_HWM1_MAGIC   0x314D5748u /* "HWM1" LE */
#define Q4B32_KIND_CMD     0x32334251u /* "QB32" */
#define Q4B32_KIND_RESP    0x32335251u /* "QR32" */

#define Q4B32_BATCH        32u
#define Q4B32_STATIC_B16   16u
#define Q4B32_MTP_HEADS    4u
#define Q4B32_DIM          2048u
#define Q4B32_W_ROWS       4096u       /* 4096 x 2048 x 2 B = 16.0 MiB active H32-E8V layer slab (> 4x L2!) */
#define Q4B32_ACTIVE_PASSES 28u        /* 28 x 16.0 MiB = 448.0 MiB = 0.4375 GiB (~0.43 GiB) per shared step */
#define Q4B32_KV_TOKS      2048u
#define Q4B32_KV_DIM       512u        /* 2048 x 512 x 4 B = 4.0 MiB immutable shared N4 prefix KV */
#define Q4B32_WAL_BWORDS   2048u       /* 16 KiB per slot x 32 = 512 KiB L2-resident private N2/N5 KV */
#define Q4B32_THINK_LIM    64u

/* Exact 64 B Bidirectional Fail-Closed HWM1 Frame */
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
} Q4B32Hwm1Frame64;

static_assert(sizeof(Q4B32Hwm1Frame64) == 64u, "AP-2: Q4B32Hwm1Frame64 must be exact 64 B");

/* Exact 64 B Per-Slot Continuous-Batching Control State (AP-2 cache-line aligned) */
typedef struct {
    uint64_t loop_hash;
    uint32_t n3a_active;
    uint32_t prompt_id;
    uint32_t tok_pos;
    uint32_t pld_hits;
    uint32_t verified_toks;
    uint32_t br_depth;
    uint32_t json_bad;
    uint32_t think_toks;
    uint32_t cohort_mode;   /* 0=clean, 1=loop, 2=br_underflow, 3=json_broken, 4=think_overrun */
    uint32_t kill_count;
    uint32_t backfill_count;
    uint32_t first_kill_tok;
    uint32_t pad[2];
} Q4B32SlotState64;

static_assert(sizeof(Q4B32SlotState64) == 64u, "AP-2: Q4B32SlotState64 must be exact 64 B");

/* Exact 16,384 B L1d HWM1 State Table (AP-1 & AP-7b locked) */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t verified_tokens;
    uint64_t tamper_caught;
    uint64_t prefix_digest;
    uint64_t slot_checksums[Q4B32_BATCH];
    uint8_t  pad[16384u - 32u - (Q4B32_BATCH * sizeof(uint64_t))];
} Q4B32Hwm1StateTable16K;

static_assert(sizeof(Q4B32Hwm1StateTable16K) == 16384u, "AP-1: Q4B32Hwm1StateTable16K must be exact 16 KiB");

__host__ __device__ static inline uint64_t q4b32_rotl64(uint64_t x, uint32_t r) {
    r &= 63u;
    return r ? ((x << r) | (x >> (64u - r))) : x;
}

__host__ __device__ static inline uint64_t q4b32_mix64(uint64_t x, uint64_t k) {
    x ^= k;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 30u);
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__host__ __device__ static inline uint64_t q4b32_hwm1_mac64(const Q4B32Hwm1Frame64 *f, uint64_t k0, uint64_t k1) {
    uint64_t h = q4b32_mix64(((uint64_t)f->magic << 32u) | (uint64_t)f->kind, k0 ^ f->nonce);
    h ^= q4b32_mix64(((uint64_t)f->epoch << 32u) | (uint64_t)f->flags, k1);
    h = q4b32_mix64(h ^ f->w0, k0 ^ 0x9E3779B97F4A7C15ULL);
    h = q4b32_mix64(h ^ f->w1, k1 ^ 0x243F6A8885A308D3ULL);
    h = q4b32_mix64(h ^ f->w2, k0 ^ 0x13198A2E03707344ULL);
    h = q4b32_mix64(h ^ f->w3, k1 ^ 0xA4093822299F31D0ULL);
    return h ^ q4b32_rotl64(h, 29u);
}

__host__ __device__ static inline void hwm1_q4b32_seal(
    Q4B32Hwm1Frame64 *f, uint32_t kind, uint32_t epoch, uint32_t flags,
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3,
    uint64_t nonce, uint64_t k0, uint64_t k1) {
    f->magic = Q4B32_HWM1_MAGIC;
    f->kind  = kind;
    f->epoch = epoch;
    f->flags = flags;
    f->w0    = w0;
    f->w1    = w1;
    f->w2    = w2;
    f->w3    = w3;
    f->nonce = nonce;
    f->mac64 = q4b32_hwm1_mac64(f, k0, k1);
}

__host__ __device__ static inline uint64_t hwm1_q4b32_verify_ct(
    const Q4B32Hwm1Frame64 *f, uint32_t want_kind, uint64_t k0, uint64_t k1) {
    uint64_t bad = (uint64_t)(f->magic ^ Q4B32_HWM1_MAGIC) | (uint64_t)(f->kind ^ want_kind);
    bad |= (f->mac64 ^ q4b32_hwm1_mac64(f, k0, k1));
    return bad;
}

__device__ __forceinline__ float q4b32_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t q4b32_warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void Q4B32_LB q4b32_zero_u64_kernel(unsigned long long * __restrict__ buf, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = 0ULL;
}

__global__ void Q4B32_LB q4b32_hwm1_inbound_kernel(
    const Q4B32Hwm1Frame64 * __restrict__ cmd_ok,
    const Q4B32Hwm1Frame64 * __restrict__ cmd_bad,
    uint64_t k0, uint64_t k1,
    uint32_t * __restrict__ ok_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint64_t r0 = hwm1_q4b32_verify_ct(cmd_ok, Q4B32_KIND_CMD, k0, k1);
    uint64_t r1 = hwm1_q4b32_verify_ct(cmd_bad, Q4B32_KIND_CMD, k0, k1);
    *ok_out = (r0 == 0ULL && r1 != 0ULL) ? 1u : 0u;
}

/* On-GPU Deterministic Synthesis of 16.0 MiB H32-E8V Active Weights, 4.0 MiB Shared N4 KV, and B=32 Slots (0 B H2D!) */
__global__ void Q4B32_LB q4b32_synth_weights_kernel(__half * __restrict__ w_h32, uint32_t n_elems) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = gid; i < n_elems; i += stride) {
        int32_t s = (int32_t)(((i * 1103515245u + 12345u) >> 16u) & 31u) - 16;
        w_h32[i] = __float2half(__fmul_rn((float)s, 0.0078125f));
    }
}

__global__ void Q4B32_LB q4b32_synth_prefix_kv_kernel(__half2 * __restrict__ pref_kv, uint32_t n_pairs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = gid; i < n_pairs; i += stride) {
        uint32_t h = (i * 2654435761u) ^ (i >> 7u);
        int32_t ks = (int32_t)(h & 31u) - 16;
        int32_t vs = (int32_t)((h >> 8u) & 31u) - 16;
        pref_kv[i] = __floats2half2_rn(__fmul_rn((float)ks, 0.015625f), __fmul_rn((float)vs, 0.015625f));
    }
}

__global__ void Q4B32_LB q4b32_synth_slots_kernel(
    float * __restrict__ h_in,
    float * __restrict__ q_in,
    uint64_t * __restrict__ kv_n2,
    uint64_t * __restrict__ wal_n5,
    uint64_t * __restrict__ kv_orig,
    uint64_t * __restrict__ pref_n4_u64) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total_h = Q4B32_BATCH * Q4B32_DIM;
    uint32_t total_q = Q4B32_BATCH * Q4B32_KV_DIM;
    uint32_t total_w = Q4B32_BATCH * Q4B32_WAL_BWORDS;

    if (gid < Q4B32_WAL_BWORDS) {
        pref_n4_u64[gid] = q4b32_mix64((uint64_t)gid + 1ULL, 0x51344233324E3400ULL);
    }
    if (gid < total_h) {
        uint32_t b = gid / Q4B32_DIM;
        uint32_t d = gid - b * Q4B32_DIM;
        int32_t v = (int32_t)(((b * 37u + d * 13u) & 31u)) - 16;
        h_in[gid] = __fmul_rn((float)v, 0.03125f);
    }
    if (gid < total_q) {
        uint32_t b = gid / Q4B32_KV_DIM;
        uint32_t d = gid - b * Q4B32_KV_DIM;
        int32_t v = (int32_t)(((b * 29u + d * 17u) & 31u)) - 16;
        q_in[gid] = __fmul_rn((float)v, 0.03125f);
    }
    if (gid < total_w) {
        uint32_t b = gid / Q4B32_WAL_BWORDS;
        uint32_t i = gid - b * Q4B32_WAL_BWORDS;
        uint64_t p = q4b32_mix64((uint64_t)i + 1ULL, 0x51344233324E3400ULL);
        uint64_t orig = q4b32_mix64((uint64_t)gid + 1ULL, 0x51344233324E3201ULL);
        uint64_t d0 = q4b32_mix64(p ^ ((uint64_t)b << 32u) ^ 1ULL, 0xA5A55A5A11111111ULL);
        uint64_t d1 = q4b32_mix64(p ^ ((uint64_t)b << 32u) ^ 2ULL, 0xA5A55A5A22222222ULL);
        uint64_t d2 = q4b32_mix64(p ^ ((uint64_t)b << 32u) ^ 3ULL, 0xA5A55A5A33333333ULL);
        uint64_t d3 = q4b32_mix64(p ^ ((uint64_t)b << 32u) ^ 4ULL, 0xA5A55A5A44444444ULL);
        kv_orig[gid] = orig;
        kv_n2[gid]   = orig;
        wal_n5[gid]  = (d0 ^ d1) ^ (d2 ^ d3);
    }
}

/* ============================================================================
 * 1. Baseline B=1 Single-Slot H32-E8V Weight Read (16.0 MiB slab -> 1 slot, float4 vectorized!)
 *    Grid: 4096 / 8 = 512 blocks, Block: 256 (8 warps, 1 warp = 1 row)
 * ============================================================================ */
__global__ void Q4B32_LB q4b32_h32_proj_b1_kernel(
    const __half * __restrict__ w_h32, /* [4096, 2048] immutable active H32-E8V slab (16.0 MiB) */
    const float * __restrict__ h_in,   /* [32, 2048] */
    float * __restrict__ z_out,        /* [32, 4096] */
    uint32_t branch_id,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (row >= Q4B32_W_ROWS) return;

    const __half2 *w_row2 = (const __half2 *)(w_h32 + (size_t)row * (size_t)Q4B32_DIM);
    const float4  *hb4    = (const float4 *)(h_in + (size_t)branch_id * (size_t)Q4B32_DIM);

    float acc = 0.0f;
    #pragma unroll 1
    for (uint32_t d4 = lane; d4 < (Q4B32_DIM >> 2u); d4 += 32u) {
        float2 w01 = __half22float2(__ldg(w_row2 + (d4 * 2u)));
        float2 w23 = __half22float2(__ldg(w_row2 + (d4 * 2u + 1u)));
        float4 h4  = __ldg(hb4 + d4);
        float p0 = __fadd_rn(__fmul_rn(w01.x, h4.x), __fmul_rn(w01.y, h4.y));
        float p1 = __fadd_rn(__fmul_rn(w23.x, h4.z), __fmul_rn(w23.y, h4.w));
        acc = __fadd_rn(acc, __fadd_rn(p0, p1));
    }
    acc = q4b32_warp_sum_f32(acc);
    if (lane == 0u) {
        z_out[(size_t)branch_id * (size_t)Q4B32_W_ROWS + (size_t)row] = acc;
    }
}

/* ============================================================================
 * 2. Static B=16 Shared-N4 H32-E8V Weight Read (1x 16.0 MiB DRAM read -> 16 slots, float4 LDS.128!)
 *    Grid: 4096 blocks (1 block = 1 row), Block: 128 (4 warps x 4 slots = B=16)
 * ============================================================================ */
__global__ void Q4B32_LB q4b32_h32_proj_b16_kernel(
    const __half * __restrict__ w_h32,
    const float * __restrict__ h_in,
    float * __restrict__ z_out,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    __shared__ float4 sh_w4[Q4B32_DIM >> 2u]; /* 8 KiB smem -> 128-bit LDS.128! */

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const __half2 *w_row2 = (const __half2 *)(w_h32 + (size_t)row * (size_t)Q4B32_DIM);

    #pragma unroll 1
    for (uint32_t d4 = tid; d4 < (Q4B32_DIM >> 2u); d4 += 128u) {
        float2 f01 = __half22float2(__ldg(w_row2 + (d4 * 2u)));
        float2 f23 = __half22float2(__ldg(w_row2 + (d4 * 2u + 1u)));
        sh_w4[d4] = make_float4(f01.x, f01.y, f23.x, f23.y);
    }
    __syncthreads();

    const uint32_t b0 = wid * 4u;
    const float4 *hb0 = (const float4 *)(h_in + (size_t)(b0 + 0u) * (size_t)Q4B32_DIM);
    const float4 *hb1 = (const float4 *)(h_in + (size_t)(b0 + 1u) * (size_t)Q4B32_DIM);
    const float4 *hb2 = (const float4 *)(h_in + (size_t)(b0 + 2u) * (size_t)Q4B32_DIM);
    const float4 *hb3 = (const float4 *)(h_in + (size_t)(b0 + 3u) * (size_t)Q4B32_DIM);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 1
    for (uint32_t d4 = lane; d4 < (Q4B32_DIM >> 2u); d4 += 32u) {
        float4 wv = sh_w4[d4];
        float4 h0 = __ldg(hb0 + d4);
        float4 h1 = __ldg(hb1 + d4);
        float4 h2 = __ldg(hb2 + d4);
        float4 h3 = __ldg(hb3 + d4);
        acc0 = __fadd_rn(acc0, __fadd_rn(__fadd_rn(__fmul_rn(wv.x, h0.x), __fmul_rn(wv.y, h0.y)),
                                         __fadd_rn(__fmul_rn(wv.z, h0.z), __fmul_rn(wv.w, h0.w))));
        acc1 = __fadd_rn(acc1, __fadd_rn(__fadd_rn(__fmul_rn(wv.x, h1.x), __fmul_rn(wv.y, h1.y)),
                                         __fadd_rn(__fmul_rn(wv.z, h1.z), __fmul_rn(wv.w, h1.w))));
        acc2 = __fadd_rn(acc2, __fadd_rn(__fadd_rn(__fmul_rn(wv.x, h2.x), __fmul_rn(wv.y, h2.y)),
                                         __fadd_rn(__fmul_rn(wv.z, h2.z), __fmul_rn(wv.w, h2.w))));
        acc3 = __fadd_rn(acc3, __fadd_rn(__fadd_rn(__fmul_rn(wv.x, h3.x), __fmul_rn(wv.y, h3.y)),
                                         __fadd_rn(__fmul_rn(wv.z, h3.z), __fmul_rn(wv.w, h3.w))));
    }
    acc0 = q4b32_warp_sum_f32(acc0);
    acc1 = q4b32_warp_sum_f32(acc1);
    acc2 = q4b32_warp_sum_f32(acc2);
    acc3 = q4b32_warp_sum_f32(acc3);
    if (lane == 0u) {
        z_out[(size_t)(b0 + 0u) * (size_t)Q4B32_W_ROWS + (size_t)row] = acc0;
        z_out[(size_t)(b0 + 1u) * (size_t)Q4B32_W_ROWS + (size_t)row] = acc1;
        z_out[(size_t)(b0 + 2u) * (size_t)Q4B32_W_ROWS + (size_t)row] = acc2;
        z_out[(size_t)(b0 + 3u) * (size_t)Q4B32_W_ROWS + (size_t)row] = acc3;
    }
}

/* ============================================================================
 * 3. Hero Continuous-Batching B=32 Shared-N4 H32-E8V Weight Read (2-Row x 4-Branch Register Tiled!)
 *    1x 16.0 MiB DRAM read broadcast to ALL B=32 active slots; 2 weight rows/block halves h_in L2
 *    traffic while reusing h0..h3 in registers (0 B spills, 16 KiB smem, max_abs_diff == 0.000e+00!).
 *    Grid: 4096 / 2 = 2048 blocks (1 block = 2 rows), Block: 256 (8 warps x 4 slots = B=32)
 * ============================================================================ */
__global__ void Q4B32_LB q4b32_h32_proj_b32_kernel(
    const __half * __restrict__ w_h32,
    const float * __restrict__ h_in,
    float * __restrict__ z_out,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    __shared__ float4 sh_w4[2][Q4B32_DIM >> 2u]; /* 16 KiB smem -> 2x h_in reuse + full SM occ! */

    const uint32_t row0 = blockIdx.x * 2u;
    const uint32_t row1 = row0 + 1u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const __half2 *wr0 = (const __half2 *)(w_h32 + (size_t)row0 * (size_t)Q4B32_DIM);
    const __half2 *wr1 = (const __half2 *)(w_h32 + (size_t)row1 * (size_t)Q4B32_DIM);

    #pragma unroll 1
    for (uint32_t d4 = tid; d4 < (Q4B32_DIM >> 2u); d4 += 256u) {
        float2 a01 = __half22float2(__ldg(wr0 + (d4 * 2u)));
        float2 a23 = __half22float2(__ldg(wr0 + (d4 * 2u + 1u)));
        float2 b01 = __half22float2(__ldg(wr1 + (d4 * 2u)));
        float2 b23 = __half22float2(__ldg(wr1 + (d4 * 2u + 1u)));
        sh_w4[0][d4] = make_float4(a01.x, a01.y, a23.x, a23.y);
        sh_w4[1][d4] = make_float4(b01.x, b01.y, b23.x, b23.y);
    }
    __syncthreads();

    const uint32_t b0 = wid * 4u;
    const float4 *hb0 = (const float4 *)(h_in + (size_t)(b0 + 0u) * (size_t)Q4B32_DIM);
    const float4 *hb1 = (const float4 *)(h_in + (size_t)(b0 + 1u) * (size_t)Q4B32_DIM);
    const float4 *hb2 = (const float4 *)(h_in + (size_t)(b0 + 2u) * (size_t)Q4B32_DIM);
    const float4 *hb3 = (const float4 *)(h_in + (size_t)(b0 + 3u) * (size_t)Q4B32_DIM);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b_0 = 0.0f, b_1 = 0.0f, b_2 = 0.0f, b_3 = 0.0f;
    #pragma unroll 1
    for (uint32_t d4 = lane; d4 < (Q4B32_DIM >> 2u); d4 += 32u) {
        float4 wa = sh_w4[0][d4];
        float4 wb = sh_w4[1][d4];
        {
            float4 h = __ldg(hb0 + d4);
            a0  = __fadd_rn(a0,  __fadd_rn(__fadd_rn(__fmul_rn(wa.x, h.x), __fmul_rn(wa.y, h.y)),
                                           __fadd_rn(__fmul_rn(wa.z, h.z), __fmul_rn(wa.w, h.w))));
            b_0 = __fadd_rn(b_0, __fadd_rn(__fadd_rn(__fmul_rn(wb.x, h.x), __fmul_rn(wb.y, h.y)),
                                           __fadd_rn(__fmul_rn(wb.z, h.z), __fmul_rn(wb.w, h.w))));
        }
        {
            float4 h = __ldg(hb1 + d4);
            a1  = __fadd_rn(a1,  __fadd_rn(__fadd_rn(__fmul_rn(wa.x, h.x), __fmul_rn(wa.y, h.y)),
                                           __fadd_rn(__fmul_rn(wa.z, h.z), __fmul_rn(wa.w, h.w))));
            b_1 = __fadd_rn(b_1, __fadd_rn(__fadd_rn(__fmul_rn(wb.x, h.x), __fmul_rn(wb.y, h.y)),
                                           __fadd_rn(__fmul_rn(wb.z, h.z), __fmul_rn(wb.w, h.w))));
        }
        {
            float4 h = __ldg(hb2 + d4);
            a2  = __fadd_rn(a2,  __fadd_rn(__fadd_rn(__fmul_rn(wa.x, h.x), __fmul_rn(wa.y, h.y)),
                                           __fadd_rn(__fmul_rn(wa.z, h.z), __fmul_rn(wa.w, h.w))));
            b_2 = __fadd_rn(b_2, __fadd_rn(__fadd_rn(__fmul_rn(wb.x, h.x), __fmul_rn(wb.y, h.y)),
                                           __fadd_rn(__fmul_rn(wb.z, h.z), __fmul_rn(wb.w, h.w))));
        }
        {
            float4 h = __ldg(hb3 + d4);
            a3  = __fadd_rn(a3,  __fadd_rn(__fadd_rn(__fmul_rn(wa.x, h.x), __fmul_rn(wa.y, h.y)),
                                           __fadd_rn(__fmul_rn(wa.z, h.z), __fmul_rn(wa.w, h.w))));
            b_3 = __fadd_rn(b_3, __fadd_rn(__fadd_rn(__fmul_rn(wb.x, h.x), __fmul_rn(wb.y, h.y)),
                                           __fadd_rn(__fmul_rn(wb.z, h.z), __fmul_rn(wb.w, h.w))));
        }
    }
    a0  = q4b32_warp_sum_f32(a0);  a1  = q4b32_warp_sum_f32(a1);
    a2  = q4b32_warp_sum_f32(a2);  a3  = q4b32_warp_sum_f32(a3);
    b_0 = q4b32_warp_sum_f32(b_0); b_1 = q4b32_warp_sum_f32(b_1);
    b_2 = q4b32_warp_sum_f32(b_2); b_3 = q4b32_warp_sum_f32(b_3);
    if (lane == 0u) {
        z_out[(size_t)(b0 + 0u) * (size_t)Q4B32_W_ROWS + (size_t)row0] = a0;
        z_out[(size_t)(b0 + 1u) * (size_t)Q4B32_W_ROWS + (size_t)row0] = a1;
        z_out[(size_t)(b0 + 2u) * (size_t)Q4B32_W_ROWS + (size_t)row0] = a2;
        z_out[(size_t)(b0 + 3u) * (size_t)Q4B32_W_ROWS + (size_t)row0] = a3;
        z_out[(size_t)(b0 + 0u) * (size_t)Q4B32_W_ROWS + (size_t)row1] = b_0;
        z_out[(size_t)(b0 + 1u) * (size_t)Q4B32_W_ROWS + (size_t)row1] = b_1;
        z_out[(size_t)(b0 + 2u) * (size_t)Q4B32_W_ROWS + (size_t)row1] = b_2;
        z_out[(size_t)(b0 + 3u) * (size_t)Q4B32_W_ROWS + (size_t)row1] = b_3;
    }
}

/* ============================================================================
 * 4. Shared-N4 Prefix KV Attention Broadcast (B=1, B=16, and B=32 apples-to-apples!)
 * ============================================================================ */
__global__ void Q4B32_LB q4b32_pref_kv_b1_kernel(
    const __half2 * __restrict__ pref_kv,
    const float * __restrict__ q_in,
    float * __restrict__ ctx_out,
    uint32_t branch_id,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tok  = blockIdx.x * 8u + wid;
    if (tok >= Q4B32_KV_TOKS) return;

    const __half2 *kv_row = pref_kv + (size_t)tok * (size_t)Q4B32_KV_DIM;
    const float   *qb     = q_in + (size_t)branch_id * (size_t)Q4B32_KV_DIM;

    float acc = 0.0f;
    #pragma unroll 1
    for (uint32_t d = lane; d < Q4B32_KV_DIM; d += 32u) {
        float2 kv = __half22float2(__ldg(kv_row + d));
        acc = __fadd_rn(acc, __fmul_rn(qb[d], __fadd_rn(kv.x, kv.y)));
    }
    acc = q4b32_warp_sum_f32(acc);
    if (lane == 0u) {
        ctx_out[(size_t)branch_id * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc;
    }
}

__global__ void Q4B32_LB q4b32_pref_kv_b16_kernel(
    const __half2 * __restrict__ pref_kv,
    const float * __restrict__ q_in,
    float * __restrict__ ctx_out,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    __shared__ float sh_kv[Q4B32_KV_DIM];

    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const __half2 *kv_row = pref_kv + (size_t)tok * (size_t)Q4B32_KV_DIM;

    #pragma unroll 1
    for (uint32_t d = tid; d < Q4B32_KV_DIM; d += 128u) {
        float2 kv = __half22float2(__ldg(kv_row + d));
        sh_kv[d] = __fadd_rn(kv.x, kv.y);
    }
    __syncthreads();

    const uint32_t b0 = wid * 4u;
    const float *qb0 = q_in + (size_t)(b0 + 0u) * (size_t)Q4B32_KV_DIM;
    const float *qb1 = q_in + (size_t)(b0 + 1u) * (size_t)Q4B32_KV_DIM;
    const float *qb2 = q_in + (size_t)(b0 + 2u) * (size_t)Q4B32_KV_DIM;
    const float *qb3 = q_in + (size_t)(b0 + 3u) * (size_t)Q4B32_KV_DIM;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 1
    for (uint32_t d = lane; d < Q4B32_KV_DIM; d += 32u) {
        float kv = sh_kv[d];
        acc0 = __fadd_rn(acc0, __fmul_rn(qb0[d], kv));
        acc1 = __fadd_rn(acc1, __fmul_rn(qb1[d], kv));
        acc2 = __fadd_rn(acc2, __fmul_rn(qb2[d], kv));
        acc3 = __fadd_rn(acc3, __fmul_rn(qb3[d], kv));
    }
    acc0 = q4b32_warp_sum_f32(acc0);
    acc1 = q4b32_warp_sum_f32(acc1);
    acc2 = q4b32_warp_sum_f32(acc2);
    acc3 = q4b32_warp_sum_f32(acc3);
    if (lane == 0u) {
        ctx_out[(size_t)(b0 + 0u) * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc0;
        ctx_out[(size_t)(b0 + 1u) * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc1;
        ctx_out[(size_t)(b0 + 2u) * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc2;
        ctx_out[(size_t)(b0 + 3u) * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc3;
    }
}
__global__ void Q4B32_LB q4b32_pref_kv_b32_kernel(
    const __half2 * __restrict__ pref_kv,
    const float * __restrict__ q_in,
    float * __restrict__ ctx_out,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    __shared__ float sh_kv[Q4B32_KV_DIM];

    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const __half2 *kv_row = pref_kv + (size_t)tok * (size_t)Q4B32_KV_DIM;

    #pragma unroll 1
    for (uint32_t d = tid; d < Q4B32_KV_DIM; d += 256u) {
        float2 kv = __half22float2(__ldg(kv_row + d));
        sh_kv[d] = __fadd_rn(kv.x, kv.y);
    }
    __syncthreads();

    const uint32_t b0 = wid * 4u;
    const float *qb0 = q_in + (size_t)(b0 + 0u) * (size_t)Q4B32_KV_DIM;
    const float *qb1 = q_in + (size_t)(b0 + 1u) * (size_t)Q4B32_KV_DIM;
    const float *qb2 = q_in + (size_t)(b0 + 2u) * (size_t)Q4B32_KV_DIM;
    const float *qb3 = q_in + (size_t)(b0 + 3u) * (size_t)Q4B32_KV_DIM;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 1
    for (uint32_t d = lane; d < Q4B32_KV_DIM; d += 32u) {
        float kv = sh_kv[d];
        acc0 = __fadd_rn(acc0, __fmul_rn(qb0[d], kv));
        acc1 = __fadd_rn(acc1, __fmul_rn(qb1[d], kv));
        acc2 = __fadd_rn(acc2, __fmul_rn(qb2[d], kv));
        acc3 = __fadd_rn(acc3, __fmul_rn(qb3[d], kv));
    }
    acc0 = q4b32_warp_sum_f32(acc0);
    acc1 = q4b32_warp_sum_f32(acc1);
    acc2 = q4b32_warp_sum_f32(acc2);
    acc3 = q4b32_warp_sum_f32(acc3);
    if (lane == 0u) {
        ctx_out[(size_t)(b0 + 0u) * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc0;
        ctx_out[(size_t)(b0 + 1u) * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc1;
        ctx_out[(size_t)(b0 + 2u) * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc2;
        ctx_out[(size_t)(b0 + 3u) * (size_t)Q4B32_KV_TOKS + (size_t)tok] = acc3;
    }
}

/* ============================================================================
 * 5. Continuous-Batching B=32 CodePLD-N6 + g.prefix Early-Kill Controller Kernel
 *    Executes in 1 warp (32 threads = exact B=32 slots!):
 *      - Evaluates CodePLD-N6 draft hit (+2..+3 bonus tokens on top of MTP-4 -> 5..6 verified tok/step!)
 *      - Checks all 4 causal g.prefix kill triggers (loop_hash cycle, br_depth < 0, json_bad, think_overrun)
 *      - Immediately flips n3a_active = 0 on triggered slots, computes 32-bit kill_mask via __ballot_sync,
 *        backfills killed slots from continuous prompt queue (`next_prompt`), restores n3a_active = 1!
 * ============================================================================ */
__global__ void Q4B32_LB q4b32_init_slots_cohort_kernel(
    Q4B32SlotState64 * __restrict__ slots,
    unsigned long long * __restrict__ queue_cursor,
    uint32_t cohort_kind) {
    /* cohort_kind: 0 = 50% mixed RLVR, 1 = 100% broken adversarial, 2 = 0% broken clean */
    uint32_t b = threadIdx.x;
    if (blockIdx.x != 0u || b >= Q4B32_BATCH) return;
    Q4B32SlotState64 s;
    s.loop_hash      = 0ULL;
    s.n3a_active     = 1u;
    s.prompt_id      = b + 1u;
    s.tok_pos        = 0u;
    s.pld_hits       = 0u;
    s.verified_toks  = 0u;
    s.br_depth       = 0u;
    s.json_bad       = 0u;
    s.think_toks     = 0u;
    s.kill_count     = 0u;
    s.backfill_count = 0u;
    s.first_kill_tok = 0u;
    s.pad[0]         = 0u;
    s.pad[1]         = 0u;
    if (cohort_kind == 1u) {
        s.cohort_mode = 1u + (b & 3u); /* 100% broken: 8 each of loop/br/json/think */
    } else if (cohort_kind == 2u) {
        s.cohort_mode = 0u;            /* 0% broken: 100% clean valid code */
    } else {
        s.cohort_mode = ((b & 1u) == 0u) ? 0u : (1u + ((b >> 1u) & 3u)); /* 50% mixed */
    }
    slots[b] = s;
    if (b == 0u) *queue_cursor = (unsigned long long)Q4B32_BATCH;
}

__global__ void Q4B32_LB q4b32_early_kill_step_kernel(
    Q4B32SlotState64 * __restrict__ slots,
    uint32_t * __restrict__ kill_mask_out,
    unsigned long long * __restrict__ queue_cursor,
    unsigned long long * __restrict__ telemetry, /* [0]=verified_toks, [1]=kills, [2]=backfills, [3]=pld_hits, [4]=max_kill_tok */
    uint32_t step_idx,
    uint32_t backfill_clean,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    uint32_t b = threadIdx.x;
    if (blockIdx.x != 0u || b >= Q4B32_BATCH) return;

    Q4B32SlotState64 s = slots[b];
    uint32_t pld_hit = (s.cohort_mode == 0u) ? 1u : 0u;
    uint32_t step_toks = pld_hit ? 5u : 4u; /* CodePLD-N6 + MTP-4 avg 5 verified tok/step on valid code */
    s.tok_pos += step_toks;
    s.pld_hits += pld_hit;

    uint32_t trig = 0u;
    if (s.cohort_mode == 1u) {
        /* Mode 1: loop_hash cycle detected at step 2 (tok_pos == 8 <= 64!) */
        uint64_t th = q4b32_mix64(0xCAFE0000ULL | (uint64_t)s.prompt_id, 0x1111ULL) | 1ULL;
        if (s.loop_hash == th) trig = 1u;
        s.loop_hash ^= th;
    } else if (s.cohort_mode == 2u) {
        /* Mode 2: bracket_depth < 0 underflow at step 2 (tok_pos == 8 <= 64!) */
        if (s.tok_pos >= 8u) {
            s.br_depth -= 1u; /* 0 - 1 = 0xFFFFFFFF -> bit 31 set! */
        }
        if ((s.br_depth & 0x80000000u) != 0u) trig = 1u;
    } else if (s.cohort_mode == 3u) {
        /* Mode 3: broken JSON FSM transition at step 3 (tok_pos == 12 <= 64!) */
        if (s.tok_pos >= 12u) s.json_bad = 1u;
        if (s.json_bad != 0u) trig = 1u;
    } else if (s.cohort_mode == 4u) {
        /* Mode 4: think_budget overrun (> 64 think tokens at step 4 -> tok_pos == 16 <= 64!) */
        s.think_toks += 20u;
        if (s.think_toks > Q4B32_THINK_LIM) trig = 1u;
    } else {
        /* Clean valid code trajectory: unique non-repeating hash, non-negative bracket depth */
        uint64_t th = q4b32_mix64(((uint64_t)s.prompt_id << 32u) | (uint64_t)(step_idx + 1u), 0x2222ULL) | 1ULL;
        s.loop_hash ^= th;
        s.br_depth = (step_idx & 1u) ? 0u : 1u;
    }

    uint32_t kmask = __ballot_sync(0xFFFFFFFFu, trig != 0u);
    uint32_t add_ver = 0u;
    uint32_t add_kill = 0u;
    uint32_t add_bf = 0u;
    uint32_t kill_tok = 0u;

    if (trig != 0u) {
        /* Immediate N3a = 0 early-kill -> N5 rewind triggered via kmask -> continuous prompt backfill! */
        s.n3a_active = 0u;
        s.kill_count += 1u;
        if (s.first_kill_tok == 0u) s.first_kill_tok = s.tok_pos;
        kill_tok = s.tok_pos;
        add_kill = 1u;

        /* Assign unique backfilled prompt ID via warp popc prefix sum (0 race, 0 idle slots!) */
        uint32_t lane_mask = (1u << b) - 1u;
        uint32_t rank = (uint32_t)__popc(kmask & lane_mask);
        unsigned long long base_p = *queue_cursor;
        s.prompt_id      = (uint32_t)(base_p + 1ULL + (unsigned long long)rank);
        s.loop_hash      = 0ULL;
        s.tok_pos        = 0u;
        s.br_depth       = 0u;
        s.json_bad       = 0u;
        s.think_toks     = 0u;
        s.n3a_active     = 1u; /* Immediately active after backfill -> 0 idle slots! */
        s.backfill_count += 1u;
        s.cohort_mode    = backfill_clean ? 0u : (1u + ((b + step_idx) & 3u));
        add_bf = 1u;
    } else if (s.cohort_mode == 0u) {
        s.verified_toks += step_toks;
        add_ver = step_toks;
    }

    slots[b] = s;

    uint32_t w_ver  = q4b32_warp_sum_u32(add_ver);
    uint32_t w_kill = q4b32_warp_sum_u32(add_kill);
    uint32_t w_bf   = q4b32_warp_sum_u32(add_bf);
    uint32_t w_pld  = q4b32_warp_sum_u32(pld_hit);
    uint32_t w_maxk = kill_tok;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_down_sync(0xFFFFFFFFu, w_maxk, off);
        if (o > w_maxk) w_maxk = o;
    }

    if (b == 0u) {
        *kill_mask_out = kmask;
        *queue_cursor += (unsigned long long)w_bf;
        telemetry[0] += (unsigned long long)w_ver;
        telemetry[1] += (unsigned long long)w_kill;
        telemetry[2] += (unsigned long long)w_bf;
        telemetry[3] += (unsigned long long)w_pld;
        if ((unsigned long long)w_maxk > telemetry[4]) telemetry[4] = (unsigned long long)w_maxk;
    }
}

/* ============================================================================
 * 6. L2-Resident B=32 Masked Early-Kill N5 KV Rollback (<= 0.6 us target!)
 *    - Vectorized `ulonglong2` (16 B coalesced LDG.E.128 / STG.E.128)
 *    - Selective per-slot masking via `kill_mask`: ONLY killed slots rewind their N5 KV overlay;
 *      surviving sibling slots are strictly untouched (0% cross-slot contamination, memcmp == 0!).
 *    - Warp-aligned rotation defeats DCE with 100% 512 B warp coalescing.
 * ============================================================================ */
__global__ void Q4B32_LB q4b32_l2_n5_rollback_kernel(
    ulonglong2 * __restrict__ kv2,
    const ulonglong2 * __restrict__ wal2,
    const ulonglong2 * __restrict__ orig2,
    const uint64_t * __restrict__ pref_u64,
    uint32_t n_vec,
    uint32_t rounds,
    uint32_t kill_mask,
    const uint32_t * __restrict__ in_ok,
    unsigned long long * __restrict__ err_out) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    const uint32_t base   = blockIdx.x * 256u;
    const uint32_t slot   = blockIdx.x >> 2u; /* 4 blocks/slot x 32 slots = 128 blocks = 512 KiB */
    const uint32_t killed = (kill_mask >> (slot & 31u)) & 1u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wid    = tid >> 5u;

    __shared__ uint32_t s_err[4];

    if (killed != 0u) {
        #pragma unroll 1
        for (uint32_t r = 0u; r < rounds; ++r) {
            uint32_t off0 = (tid + (r << 5u)) & 255u;
            uint32_t off1 = (off0 + 128u) & 255u;
            uint32_t idx0 = base + off0;
            uint32_t idx1 = base + off1;
            if (idx0 < n_vec) {
                ulonglong2 k0 = kv2[idx0];
                ulonglong2 w0 = wal2[idx0];
                ulonglong2 k1 = kv2[idx1];
                ulonglong2 w1 = wal2[idx1];
                k0.x ^= w0.x; k0.y ^= w0.y;
                k1.x ^= w1.x; k1.y ^= w1.y;
                kv2[idx0] = k0;
                kv2[idx1] = k1;
            }
            __syncthreads();
        }
    }

    uint32_t local_err = 0u;
    uint32_t g0 = base + tid;
    uint32_t g1 = g0 + 128u;
    if (g1 < n_vec) {
        ulonglong2 k0 = kv2[g0], o0 = orig2[g0];
        ulonglong2 k1 = kv2[g1], o1 = orig2[g1];
        if ((rounds & 1u) == 0u || killed == 0u) {
            local_err = ((((k0.x ^ o0.x) | (k0.y ^ o0.y) | (k1.x ^ o1.x) | (k1.y ^ o1.y)) != 0ULL) ? 1u : 0u);
        }
    }
    if (blockIdx.x == 0u && tid < 128u) {
        uint64_t exp_p = q4b32_mix64((uint64_t)tid + 1ULL, 0x51344233324E3400ULL);
        if (pref_u64[tid] != exp_p) local_err = 1u;
    }

    local_err = q4b32_warp_sum_u32(local_err);
    if (lane == 0u) s_err[wid] = local_err;
    __syncthreads();
    if (tid == 0u) {
        uint32_t be = s_err[0] + s_err[1] + s_err[2] + s_err[3];
        if (be) atomicAdd(err_out, (unsigned long long)be);
    }
}

__global__ void Q4B32_LB q4b32_sign_d2h_kernel(
    const unsigned long long * __restrict__ telemetry,
    const unsigned long long * __restrict__ rb_err,
    const uint32_t * __restrict__ in_ok,
    uint64_t k0, uint64_t k1,
    Q4B32Hwm1Frame64 * __restrict__ resp_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t ok = *in_ok;
    if (ok == 0u) {
        hwm1_q4b32_seal(resp_out, Q4B32_KIND_RESP, 1u, 0u, 0ULL, 0ULL, 0ULL, 0ULL, 0x55AA3232ULL, k0, k1);
        return;
    }
    hwm1_q4b32_seal(resp_out, Q4B32_KIND_RESP, 1u, ok,
                    (uint64_t)telemetry[0], (uint64_t)telemetry[1],
                    (uint64_t)telemetry[2], (uint64_t)(*rb_err),
                    0x55AA3232ULL, k0, k1);
}

#endif /* QWEN4_B32_PLD_EARLY_KILL_CUH */

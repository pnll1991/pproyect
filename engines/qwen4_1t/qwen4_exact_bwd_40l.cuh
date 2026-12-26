#ifndef COLONY_QWEN4_EXACT_BWD_40L_CUH
#define COLONY_QWEN4_EXACT_BWD_40L_CUH

/*
 * qwen4_exact_bwd_40l.cuh — Waves B1..B3 Pure-Softspace Exact 40-Layer Chain-Rule Backprop
 *
 * Implements all 5 local accelerators on RTX 3070 8 GiB + low-RAM host (< 0.5 GiB extra RAM, 0 B swap):
 *   1. 1 Batched Tensor-Core Forward (l=0..39) + 1 Streaming Online-Softmax lm_head Grad Pass
 *      (0 B PCIe logits, 0 CPU syncs) + 1 Batched Tensor-Core Backward (l=39..0).
 *   2. Multi-Sequence Packing (B_train = 2..4 into T <= 512) with exact per-sequence causal
 *      mask boundaries (`seq_id[T]`, `local_pos[T]`, 0.0 cross-sequence leakage).
 *   3. 100%-In-VRAM 40-Layer Dense Trunk + Compact Pinned Activation Checkpointing
 *      (<= 320 MiB hyper_in + <= 80 MiB moe_out = 400 MiB < 0.5 GiB host RAM, async T-N2 stream).
 *   4. Exact Analytical Reverse-Mode Adjoints across all 40 layers (RMSNorm, hyper-connections,
 *      30 Gated DeltaNet layers, 10 GQA attention layers, Layer-1 PLE, shared expert SwiGLU,
 *      moe_gate router + N3a-gated active VRAM routed MoE), gated by --grad-check < 1e-4.
 *   5. Full-Depth 40-Layer Input-Side Linear LoRA v2 ("MLR2": o_proj/lin_out, sh_down_proj,
 *      attn_q/lin_qkv, moe_gate) + Fused On-GPU FP32 AdamW (N4 Full-H32 shadow master +
 *      APEX-100 stochastic rounding) + K_accum + SC-049 nullspace projection (< 1e-12) +
 *      L1 O(changed) incremental seal + N5 XOR WAL (memcmp == 0) + lossless BF16 Track A merge.
 *
 * Pure-Softspace invariants: 0 C++ STL, 0 hot cudaMemset, 0 hot LUTs, 0 FMA, 0 sm_75 LDGSTS, 0 B GPU stack.
 */

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hwm1_n2_mlora.cuh"
#include "qwen4_mlora_train_n4.cuh"

#define Q4B_MAX_T            512
#define Q4B_MAX_SEQS         8
#define Q4B_DN_CHUNK         32
#define Q4B_DN_MAX_CHUNKS    (Q4B_MAX_T / Q4B_DN_CHUNK) /* 16 chunks -> 32 MiB S_ckpt */
#define Q4B_DN_HEAD_GROUP    8                          /* 4 waves x 8 heads -> 16 MiB S_chunk */
#define Q4B_LM_VCHUNK        8192                       /* 16 MiB Q8 ping-pong + 32 MiB BF16 inside 64 MiB d_w_big */

#define Q4B_MLORA2_SITES     4
#define Q4B_MLORA2_MAX_RANK  24
#define Q4B_MLORA2_DEFAULT_R 16
#define Q4B_MLORA2_MAX_BYTES (64u * 1024u * 1024u)

/* Site layout per layer (exact input-side linear LoRA for lossless Track A BF16 merge):
 *   Site 0: o_proj / lin_out     [out=2048, in=4096] -> A[R,4096], B[2048,R] (6144*R)
 *   Site 1: sh_down_proj         [out=2048, in=512]  -> A[R,512],  B[2048,R] (2560*R)
 *   Site 2: attn_q / lin_qkv     [out=8192, in=2048] -> A[R,2048], B[8192,R] (10240*R)
 *   Site 3: moe_gate router      [out=256,  in=2048] -> A[R,2048], B[256,R]  (2304*R)
 *   Total per layer = 21248 * R params (R=16, 40L -> 13,598,720 params = 25.94 MiB FP16)
 */
static inline int q4b_site_in_dim(int site) {
    if (site == 0) return 4096;
    if (site == 1) return 512;
    return 2048;
}

static inline int q4b_site_out_dim(int site) {
    if (site == 0) return 2048;
    if (site == 1) return 2048;
    if (site == 2) return 8192;
    return 256;
}

static inline size_t q4b_site_a_elems(int site, int rank) {
    return (size_t)rank * (size_t)q4b_site_in_dim(site);
}

static inline size_t q4b_site_b_elems(int site, int rank) {
    return (size_t)q4b_site_out_dim(site) * (size_t)rank;
}

static inline size_t q4b_site_total_elems(int site, int rank) {
    return q4b_site_a_elems(site, rank) + q4b_site_b_elems(site, rank);
}

static inline size_t q4b_layer_total_elems(int rank) {
    return (size_t)21248u * (size_t)rank;
}

static inline size_t q4b_site_offset_in_layer(int site, int rank) {
    size_t off = 0u;
    for (int s = 0; s < site; ++s) off += q4b_site_total_elems(s, rank);
    return off;
}

/* 64 B HWM1/MLR2/DAAT Header for Full-Depth 40-Layer Input-Side Linear LoRA */
typedef struct {
    uint8_t  magic[4];      /* "HWM1" */
    uint8_t  submagic[4];   /* "MLR2" */
    uint32_t version;       /* 2 */
    uint32_t num_layers;    /* 40 */
    uint32_t dim;           /* 2048 */
    uint32_t rank;          /* 8..24 (default 16) */
    uint32_t sites;         /* 4 (o_proj/lin_out, sh_down, attn_q/lin_qkv, moe_gate) */
    float    scale;         /* alpha / rank */
    uint8_t  daat[4];       /* "DAAT" */
    uint32_t payload_bytes; /* num_layers * 21248 * rank * 2 */
    uint32_t imp3_mac32;    /* IMP-3 keyed ARX MAC32 over hdr + payload */
    uint32_t params_count;  /* num_layers * 21248 * rank */
    uint32_t epoch;
    uint32_t flags;         /* bit0=exact40l, bit1=sc049, bit2=n4_adamw */
    uint32_t reserved[2];
} SsHwm1MloraV2Hdr64;
static_assert(sizeof(SsHwm1MloraV2Hdr64) == 64u, "AP-2: SsHwm1MloraV2Hdr64 must be exact 64 B");

/* 64 B Packed-Sequence Exact 40L Training Control Frame (Bidirectional Fail-Closed HWM1) */
typedef struct {
    uint32_t magic;         /* 0x314D5748 "HWM1" */
    uint32_t kind;          /* 0x30344251 "QB40" */
    uint32_t step_id;
    uint16_t total_toks;    /* 1..512 */
    uint16_t n_seqs;        /* 1..8 */
    uint16_t k_accum;       /* 1..32 */
    uint16_t flags;         /* bit0=do_opt_step, bit1=moe_bwd_vram, bit2=moe_bwd_full, bit3=sc049 */
    float    lr;
    float    weight_decay;
    float    grad_clip;
    float    beta1;
    float    beta2;
    float    eps;
    uint64_t digest_lo;
    uint32_t seed;
    uint32_t mac32;         /* IMP-3 ARX MAC32 over bytes [0..59] */
} Q4Exact40LFrame64;
static_assert(sizeof(Q4Exact40LFrame64) == 64u, "AP-2: Q4Exact40LFrame64 must be exact 64 B");

static inline uint32_t q4b_compute_v2_mac32(const SsHwm1MloraV2Hdr64* hdr, const uint8_t* payload, uint32_t key) {
    SsHwm1MloraHdr64 alias;
    memcpy(&alias, hdr, sizeof(alias));
    return mlora_compute_imp3_mac32(&alias, payload, key);
}

static inline int q4b_verify_v2_header_and_payload(const SsHwm1MloraV2Hdr64* hdr, const uint8_t* payload, uint32_t key) {
    if (!hdr || !payload) return 0;
    if (hdr->magic[0] != 'H' || hdr->magic[1] != 'W' || hdr->magic[2] != 'M' || hdr->magic[3] != '1') return 0;
    if (hdr->submagic[0] != 'M' || hdr->submagic[1] != 'L' || hdr->submagic[2] != 'R' || hdr->submagic[3] != '2') return 0;
    if (hdr->daat[0] != 'D' || hdr->daat[1] != 'A' || hdr->daat[2] != 'A' || hdr->daat[3] != 'T') return 0;
    if (hdr->version != 2u || hdr->num_layers != 40u || hdr->dim != 2048u) return 0;
    if (hdr->rank == 0u || hdr->rank > Q4B_MLORA2_MAX_RANK || hdr->sites != Q4B_MLORA2_SITES) return 0;
    uint64_t exp_params = (uint64_t)hdr->num_layers * (uint64_t)q4b_layer_total_elems((int)hdr->rank);
    if (exp_params != (uint64_t)hdr->params_count) return 0;
    if (exp_params * 2ULL != (uint64_t)hdr->payload_bytes) return 0;
    if (hdr->payload_bytes > Q4B_MLORA2_MAX_BYTES) return 0;
    return (q4b_compute_v2_mac32(hdr, payload, key) == hdr->imp3_mac32) ? 1 : 0;
}

static inline uint32_t q4b_frame64_mac32(const Q4Exact40LFrame64* f, uint32_t key) {
    const uint32_t* w = (const uint32_t*)f;
    uint32_t v0 = 0x6A09E667u ^ key;
    uint32_t v1 = 0xBB67AE85u ^ 0x30344251u;
    uint32_t v2 = 0x3C6EF372u;
    uint32_t v3 = 0xA54FF53Au;
    for (int i = 0; i < 15; ++i) {
        v0 ^= w[i];
        v2 += w[i];
        mlora_arx_round(&v0, &v1, &v2, &v3);
    }
    for (int r = 0; r < 4; ++r) mlora_arx_round(&v0, &v1, &v2, &v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

static inline int q4b_verify_inbound_frame64(const Q4Exact40LFrame64* f, uint32_t key) {
    if (!f) return 0;
    if (f->magic != 0x314D5748u || f->kind != 0x30344251u) return 0;
    if (f->total_toks == 0u || f->total_toks > Q4B_MAX_T) return 0;
    if (f->n_seqs == 0u || f->n_seqs > Q4B_MAX_SEQS) return 0;
    return (q4b_frame64_mac32(f, key) == f->mac32) ? 1 : 0;
}

/* ============================================================================
 * Zero-Memset, Cast & Math Helpers (0 cudaMemset, 0 FMA, 0 B GPU stack)
 * ============================================================================ */

__device__ __forceinline__ float q4b_bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 q4b_f32_to_bf16(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float q4b_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float q4b_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float q4b_silu_grad(float x) {
    float s = q4b_sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}
__device__ __forceinline__ float q4b_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__global__ __launch_bounds__(256) void k_q4b_zero_f32(float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

__global__ __launch_bounds__(256) void k_q4b_zero_bf16(__nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n) dst[i] = q4b_f32_to_bf16(0.0f);
}

__global__ __launch_bounds__(256) void k_q4b_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n) dst[i] = q4b_f32_to_bf16(src[i]);
}

__global__ __launch_bounds__(256) void k_q4b_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n) dst[i] = q4b_bf16_to_f32(src[i]);
}

__global__ __launch_bounds__(256) void k_q4b_add_f32_inplace(float* __restrict__ dst, const float* __restrict__ add, size_t n) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n) dst[i] = dst[i] + add[i];
}

__global__ __launch_bounds__(256) void k_q4b_f16_to_f32_bulk(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ __launch_bounds__(256) void k_q4b_f16_to_bf16_bulk(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n) dst[i] = q4b_f32_to_bf16(__half2float(src[i]));
}

__global__ __launch_bounds__(256) void k_q4b_add_f32_to_bf16_inplace(
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ add_f32,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n) dst[i] = q4b_f32_to_bf16(q4b_bf16_to_f32(dst[i]) + add_f32[i]);
}

__global__ __launch_bounds__(256) void k_q4b_gather_active_bf16(
    const __nv_bfloat16* __restrict__ src,
    const int* __restrict__ act_pos,
    __nv_bfloat16* __restrict__ dst,
    int M_act, int dim
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= M_act * dim) return;
    int m = idx / dim;
    int d = idx % dim;
    dst[idx] = src[(size_t)act_pos[m] * (size_t)dim + (size_t)d];
}

__global__ __launch_bounds__(256) void k_q4b_init_lm_online_state(
    float* __restrict__ m_max,
    float* __restrict__ l_sum,
    float* __restrict__ z_tgt,
    int M_act
) {
    int m = (int)blockIdx.x * 256 + threadIdx.x;
    if (m < M_act) {
        m_max[m] = -1e30f;
        l_sum[m] = 0.0f;
        z_tgt[m] = 0.0f;
    }
}

/* Packed Layer-1 PLE Forward on GPU (strictly resets conv history at seq_id boundaries!)
 * Grid: 4 blocks (stream c = 0..3) or 1 block? Let's use 1 block per channel group:
 * Stage A (Grid: T * 4, Block: 256): computes sig[t,c], gv[t,c,d], gvn[t,c,d] */
__global__ __launch_bounds__(256) void k_q4b_ple_packed_stage_a(
    const __nv_bfloat16* __restrict__ kn,    /* [T, 4, 2048] */
    const __nv_bfloat16* __restrict__ qn,    /* [T, 4, 2048] */
    const __nv_bfloat16* __restrict__ val,   /* [T, 2048] */
    const __nv_bfloat16* __restrict__ nc_w,  /* [4, 2048] */
    float* __restrict__ sig_out,             /* [T, 4] */
    float* __restrict__ gv_out,              /* [T, 4, 2048] */
    float* __restrict__ gvn_out              /* [T, 4, 2048] */
) {
    int tc = (int)blockIdx.x;
    int t = tc / 4;
    int c = tc % 4;
    int tid = threadIdx.x;
    size_t base = (size_t)tc * 2048u;
    const float inv_sq = 0.02209708691207961f; /* 1 / sqrt(2048) */

    float dot = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        dot += q4b_bf16_to_f32(kn[base + d]) * q4b_bf16_to_f32(qn[base + d]);
    }
    __shared__ float sm[256];
    sm[tid] = dot;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    float g = sm[0] * inv_sq;
    __syncthreads();
    float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * ((g >= 0.0f) ? 1.0f : -1.0f);
    float sig = q4b_sigmoid(gs);
    if (tid == 0) sig_out[tc] = sig;

    float ss = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        float v = sig * q4b_bf16_to_f32(val[(size_t)t * 2048u + (size_t)d]);
        gv_out[base + d] = v;
        ss += v * v;
    }
    sm[tid] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    float inv_r = rsqrtf(sm[0] / 2048.0f + 1e-6f);
    for (int d = tid; d < 2048; d += 256) {
        gvn_out[base + d] = gv_out[base + d] * inv_r * (1.0f + q4b_bf16_to_f32(nc_w[(size_t)c * 2048u + (size_t)d]));
    }
}

/* Stage B (Grid: (8192 + 255)/256, Block: 256): dilated stride-3 causal conv1d + silu + residual inject */
__global__ __launch_bounds__(256) void k_q4b_ple_packed_stage_b(
    const float* __restrict__ gv,           /* [T, 8192] */
    const float* __restrict__ gvn,          /* [T, 8192] */
    const __nv_bfloat16* __restrict__ c_w,  /* [8192, 4] */
    const uint8_t* __restrict__ seq_id,     /* [T] */
    __nv_bfloat16* __restrict__ hyper,      /* [T, 8192] in/out */
    int T
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= 8192) return;
    float w0 = q4b_bf16_to_f32(c_w[(size_t)idx * 4u + 0u]);
    float w1 = q4b_bf16_to_f32(c_w[(size_t)idx * 4u + 1u]);
    float w2 = q4b_bf16_to_f32(c_w[(size_t)idx * 4u + 2u]);
    float w3 = q4b_bf16_to_f32(c_w[(size_t)idx * 4u + 3u]);
    for (int t = 0; t < T; ++t) {
        uint8_t sid = seq_id[t];
        float h0 = (t >= 9 && seq_id[t - 9] == sid) ? gvn[(size_t)(t - 9) * 8192u + (size_t)idx] : 0.0f;
        float h3 = (t >= 6 && seq_id[t - 6] == sid) ? gvn[(size_t)(t - 6) * 8192u + (size_t)idx] : 0.0f;
        float h6 = (t >= 3 && seq_id[t - 3] == sid) ? gvn[(size_t)(t - 3) * 8192u + (size_t)idx] : 0.0f;
        float h9 = gvn[(size_t)t * 8192u + (size_t)idx];
        float cv = h0 * w0 + h3 * w1 + h6 * w2 + h9 * w3;
        size_t off = (size_t)t * 8192u + (size_t)idx;
        hyper[off] = q4b_f32_to_bf16(q4b_bf16_to_f32(hyper[off]) + gv[off] + q4b_silu(cv));
    }
}

/* Packed Layer-1 PLE Backward Stage B: computes d_gvn[T, 8192] from d_hyper[T, 8192] */
__global__ __launch_bounds__(256) void k_q4b_ple_packed_bwd_stage_b(
    const float* __restrict__ gvn,
    const __nv_bfloat16* __restrict__ c_w,
    const uint8_t* __restrict__ seq_id,
    const float* __restrict__ d_hyper,
    float* __restrict__ d_gvn_out,
    int T
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= 8192) return;
    float w0 = q4b_bf16_to_f32(c_w[(size_t)idx * 4u + 0u]);
    float w1 = q4b_bf16_to_f32(c_w[(size_t)idx * 4u + 1u]);
    float w2 = q4b_bf16_to_f32(c_w[(size_t)idx * 4u + 2u]);
    float w3 = q4b_bf16_to_f32(c_w[(size_t)idx * 4u + 3u]);

    for (int t = 0; t < T; ++t) {
        uint8_t sid = seq_id[t];
        float acc = 0.0f;
        /* Contribute to t (w3), t+3 (w2), t+6 (w1), t+9 (w0) */
        const int offs[4] = {0, 3, 6, 9};
        const float ws[4] = {w3, w2, w1, w0};
        for (int k = 0; k < 4; ++k) {
            int tp = t + offs[k];
            if (tp >= T || seq_id[tp] != sid) continue;
            float h0 = (tp >= 9 && seq_id[tp - 9] == sid) ? gvn[(size_t)(tp - 9) * 8192u + (size_t)idx] : 0.0f;
            float h3 = (tp >= 6 && seq_id[tp - 6] == sid) ? gvn[(size_t)(tp - 6) * 8192u + (size_t)idx] : 0.0f;
            float h6 = (tp >= 3 && seq_id[tp - 3] == sid) ? gvn[(size_t)(tp - 3) * 8192u + (size_t)idx] : 0.0f;
            float h9 = gvn[(size_t)tp * 8192u + (size_t)idx];
            float cv = h0 * w0 + h3 * w1 + h6 * w2 + h9 * w3;
            float dcv = d_hyper[(size_t)tp * 8192u + (size_t)idx] * q4b_silu_grad(cv);
            acc += dcv * ws[k];
        }
        d_gvn_out[(size_t)t * 8192u + (size_t)idx] = acc;
    }
}

/* Packed Layer-1 PLE Backward Stage A: computes d_qn[T, 4, 2048] from d_hyper + d_gvn */
__global__ __launch_bounds__(256) void k_q4b_ple_packed_bwd_stage_a(
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ val,
    const __nv_bfloat16* __restrict__ nc_w,
    const float* __restrict__ gv,
    const float* __restrict__ d_hyper,
    const float* __restrict__ d_gvn,
    float* __restrict__ d_qn_out
) {
    int tc = (int)blockIdx.x;
    int t = tc / 4;
    int c = tc % 4;
    int tid = threadIdx.x;
    size_t base = (size_t)tc * 2048u;
    const float inv_sq = 0.02209708691207961f;

    __shared__ float sm[256];
    float dot = 0.0f, ss = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        dot += q4b_bf16_to_f32(kn[base + d]) * q4b_bf16_to_f32(qn[base + d]);
        float v = gv[base + d];
        ss += v * v;
    }
    sm[tid] = dot;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    float g = sm[0] * inv_sq;
    __syncthreads();
    float abs_g = fabsf(g);
    float gs = sqrtf(fmaxf(abs_g, 1e-6f)) * ((g >= 0.0f) ? 1.0f : -1.0f);
    float sig = q4b_sigmoid(gs);
    float dgs_dg = (abs_g > 1e-6f) ? (0.5f / sqrtf(abs_g)) : 0.0f;

    sm[tid] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    float inv_r = rsqrtf(sm[0] / 2048.0f + 1e-6f);
    __syncthreads();

    float dot_ux = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        float u = d_gvn[base + d] * (1.0f + q4b_bf16_to_f32(nc_w[(size_t)c * 2048u + (size_t)d]));
        dot_ux += u * (gv[base + d] * inv_r);
    }
    sm[tid] = dot_ux;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    float mean_ux = sm[0] / 2048.0f;
    __syncthreads();

    float d_sig = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        float u = d_gvn[base + d] * (1.0f + q4b_bf16_to_f32(nc_w[(size_t)c * 2048u + (size_t)d]));
        float dgv = d_hyper[base + d] + inv_r * (u - (gv[base + d] * inv_r) * mean_ux);
        d_sig += dgv * q4b_bf16_to_f32(val[(size_t)t * 2048u + (size_t)d]);
    }
    sm[tid] = d_sig;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    float d_dot = sm[0] * sig * (1.0f - sig) * dgs_dg * inv_sq;

    for (int d = tid; d < 2048; d += 256) {
        d_qn_out[base + d] = d_dot * q4b_bf16_to_f32(kn[base + d]);
    }
}

/* Fast inference/decode kernel for MLR2 input-side linear LoRA: y[B, Out] += scale * B_mat[Out, R] @ (A_mat[R, In] @ x[B, In])
 * Grid: dim3(B, (Out + 255) / 256), Block: 256 -> Wait: compute z[B, R] in 1 small kernel, then add B@z! */
__global__ __launch_bounds__(256) void k_q4b_lora2_proj_z_bf16(
    const __nv_bfloat16* __restrict__ x,   /* [T, In] */
    const __half* __restrict__ A,          /* [R, In] */
    float* __restrict__ z_out,             /* [T, R] */
    int T, int In, int R
) {
    int tr = (int)blockIdx.x;
    int t = tr / R;
    int r = tr % R;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xt = x + (size_t)t * (size_t)In;
    const __half* Ar = A + (size_t)r * (size_t)In;
    float acc = 0.0f;
    for (int d = tid; d < In; d += 256) {
        acc += __half2float(__ldg(Ar + d)) * q4b_bf16_to_f32(__ldg(xt + d));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        z_out[(size_t)t * (size_t)R + (size_t)r] = sum;
    }
}

__global__ __launch_bounds__(256) void k_q4b_lora2_add_bz_bf16(
    __nv_bfloat16* __restrict__ y,         /* [T, Out] in/out */
    const __half* __restrict__ B_mat,      /* [Out, R] */
    const float* __restrict__ z_in,        /* [T, R] */
    int T, int Out, int R, float scale
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * Out) return;
    int t = idx / Out;
    int o = idx % Out;
    const __half* Bo = B_mat + (size_t)o * (size_t)R;
    const float* zt = z_in + (size_t)t * (size_t)R;
    float delta = 0.0f;
    for (int r = 0; r < R; ++r) {
        delta += __half2float(__ldg(Bo + r)) * zt[r];
    }
    y[idx] = q4b_f32_to_bf16(q4b_bf16_to_f32(y[idx]) + scale * delta);
}

__global__ __launch_bounds__(256) void k_q4b_lora2_add_bz_f32(
    float* __restrict__ y,                 /* [T, Out] in/out (moe_gate logits) */
    const __half* __restrict__ B_mat,      /* [Out, R] */
    const float* __restrict__ z_in,        /* [T, R] */
    int T, int Out, int R, float scale
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * Out) return;
    int t = idx / Out;
    int o = idx % Out;
    const __half* Bo = B_mat + (size_t)o * (size_t)R;
    const float* zt = z_in + (size_t)t * (size_t)R;
    float delta = 0.0f;
    for (int r = 0; r < R; ++r) {
        delta += __half2float(__ldg(Bo + r)) * zt[r];
    }
    y[idx] = y[idx] + scale * delta;
}

/* ============================================================================
 * WAVE B1 KERNELS: Packed-Sequence Forward (Zero Cross-Sequence Leakage)
 * ============================================================================ */

/* Packed causal conv1d (k=4) + SiLU: reads x_in [T, C], writes y_out [T, C].
 * Resets conv state cleanly to 0 at every `seq_id[t] != seq_id[t-1]` boundary! */
__global__ __launch_bounds__(256) void k_q4b_causal_conv1d_packed_fwd(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    const uint8_t* __restrict__ seq_id,
    __nv_bfloat16* __restrict__ y_out,
    int T, int C
) {
    int c = (int)blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float w0 = q4b_bf16_to_f32(w[(size_t)c * 4u + 0u]);
    float w1 = q4b_bf16_to_f32(w[(size_t)c * 4u + 1u]);
    float w2 = q4b_bf16_to_f32(w[(size_t)c * 4u + 2u]);
    float w3 = q4b_bf16_to_f32(w[(size_t)c * 4u + 3u]);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    uint8_t prev_sid = 255u;
    for (int t = 0; t < T; ++t) {
        uint8_t sid = seq_id[t];
        if (t == 0 || sid != prev_sid) {
            s0 = 0.0f; s1 = 0.0f; s2 = 0.0f;
            prev_sid = sid;
        }
        size_t off = (size_t)t * (size_t)C + (size_t)c;
        float cur = q4b_bf16_to_f32(x_in[off]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        y_out[off] = q4b_f32_to_bf16(q4b_silu(acc));
        s0 = s1; s1 = s2; s2 = cur;
    }
}

/* Packed Gated DeltaNet Forward with chunk boundary FP32 state checkpoints (every Q4B_DN_CHUNK=32 tokens).
 * Grid: 32 blocks (hv = 0..31), Block: 128 threads (d = 0..127), 0 B GPU stack. */
__global__ __launch_bounds__(128, 2) void k_q4b_gated_deltanet_packed_fwd(
    const __nv_bfloat16* __restrict__ qkv,      /* [T, 8192] */
    const __nv_bfloat16* __restrict__ a_proj,   /* [T, 32] */
    const __nv_bfloat16* __restrict__ b_proj,   /* [T, 32] */
    const __nv_bfloat16* __restrict__ a_log,    /* [32] */
    const __nv_bfloat16* __restrict__ dt_bias,  /* [32] */
    const uint8_t* __restrict__ seq_id,         /* [T] */
    float* __restrict__ S_work,                 /* [32, 128, 128] */
    float* __restrict__ S_ckpt,                 /* [Q4B_DN_MAX_CHUNKS, 32, 128, 128] optional (NULL ok) */
    float* __restrict__ out,                    /* [T, 32, 128] */
    int T
) {
    const int hv = (int)blockIdx.x;
    const int hk = hv >> 1;
    const int d  = threadIdx.x;
    float* S_head = S_work + (size_t)hv * 16384u;
    const float exp_alog = expf(q4b_bf16_to_f32(a_log[hv]));
    const float dtb = q4b_bf16_to_f32(dt_bias[hv]);
    const float inv_sqrt_128 = 0.08838834764831845f; /* 1 / sqrt(128) */

    __shared__ float sq[128], sk[128], s_red[128];
    uint8_t prev_sid = 255u;

    for (int t = 0; t < T; ++t) {
        uint8_t sid = seq_id[t];
        if (t == 0 || sid != prev_sid) {
            for (int k = 0; k < 128; ++k) S_head[k * 128 + d] = 0.0f;
            prev_sid = sid;
        }
        if (S_ckpt != NULL && (t % Q4B_DN_CHUNK) == 0) {
            int ch = t / Q4B_DN_CHUNK;
            float* dst_ck = S_ckpt + (((size_t)ch * 32u + (size_t)hv) * 16384u);
            for (int k = 0; k < 128; ++k) dst_ck[k * 128 + d] = S_head[k * 128 + d];
        }

        const __nv_bfloat16* row = qkv + (size_t)t * 8192u;
        float qv = q4b_bf16_to_f32(row[hk * 128 + d]);
        float kv = q4b_bf16_to_f32(row[2048 + hk * 128 + d]);
        float vv = q4b_bf16_to_f32(row[4096 + hv * 128 + d]);

        s_red[d] = qv * qv;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
        sq[d] = qv * rsqrtf(s_red[0] + 1e-6f) * inv_sqrt_128;
        __syncthreads();

        s_red[d] = kv * kv;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
        sk[d] = kv * rsqrtf(s_red[0] + 1e-6f);
        __syncthreads();

        float g = -exp_alog * q4b_softplus(q4b_bf16_to_f32(a_proj[t * 32 + hv]) + dtb);
        float decay = expf(g);
        float beta = q4b_sigmoid(q4b_bf16_to_f32(b_proj[t * 32 + hv]));

        float kv_mem = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float s_kd = S_head[k * 128 + d] * decay;
            S_head[k * 128 + d] = s_kd;
            kv_mem += s_kd * sk[k];
        }
        float delta_d = (vv - kv_mem) * beta;
        float o_d = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float s_new = S_head[k * 128 + d] + sk[k] * delta_d;
            S_head[k * 128 + d] = s_new;
            o_d += s_new * sq[k];
        }
        out[((size_t)t * 32u + (size_t)hv) * 128u + (size_t)d] = o_d;
        __syncthreads();
    }
}

/* Packed Partial NeoX RoPE (dir = +1.0f for forward, -1.0f for inverse backward) using per-token local_pos[t] */
__global__ __launch_bounds__(256) void k_q4b_partial_rope_packed_bf16(
    __nv_bfloat16* __restrict__ qk,
    const uint16_t* __restrict__ local_pos,
    int T, int n_heads, int head_dim, float dir_sign
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    const int half = 32; /* Q4_ATTN_ROPE_DIM / 2 */
    if (idx >= T * n_heads * half) return;
    int j = idx % half;
    int th = idx / half;
    int t = th / n_heads;
    int pos = (int)local_pos[t];
    float freq = exp2f(-((float)(2 * j) / 64.0f) * 23.253496664211536f);
    float ang = (float)pos * freq * dir_sign;
    float c = cosf(ang), s = sinf(ang);
    size_t off = (size_t)th * (size_t)head_dim;
    float x0 = q4b_bf16_to_f32(qk[off + j]);
    float x1 = q4b_bf16_to_f32(qk[off + j + half]);
    qk[off + j]        = q4b_f32_to_bf16(x0 * c - x1 * s);
    qk[off + j + half] = q4b_f32_to_bf16(x1 * c + x0 * s);
}

__global__ __launch_bounds__(256) void k_q4b_partial_rope_packed_f32(
    float* __restrict__ dqk,
    const uint16_t* __restrict__ local_pos,
    int T, int n_heads, int head_dim, float dir_sign
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    const int half = 32;
    if (idx >= T * n_heads * half) return;
    int j = idx % half;
    int th = idx / half;
    int t = th / n_heads;
    int pos = (int)local_pos[t];
    float freq = exp2f(-((float)(2 * j) / 64.0f) * 23.253496664211536f);
    float ang = (float)pos * freq * dir_sign;
    float c = cosf(ang), s = sinf(ang);
    size_t off = (size_t)th * (size_t)head_dim;
    float x0 = dqk[off + j];
    float x1 = dqk[off + j + half];
    dqk[off + j]        = x0 * c - x1 * s;
    dqk[off + j + half] = x1 * c + x0 * s;
}

/* Packed Exact BF16/FP32 Flash-Style GQA Forward:
 *   Strictly isolates sequences via `seq_id[j] == seq_id[i] && j <= i`!
 *   Saves `R_out` (pre-gate attention result), `O_out = R_out * sigmoid(gate)`, and `lse[T, 16]` for exact Flash backward!
 *   Grid: T * 16, Block: 256. */
__global__ __launch_bounds__(256) void k_q4b_gqa_attn_packed_fwd(
    const __nv_bfloat16* __restrict__ q,      /* [T, 16, 256] */
    const __nv_bfloat16* __restrict__ gate,   /* [T, 16, 256] */
    const __nv_bfloat16* __restrict__ k_in,   /* [T, 2, 256] */
    const __nv_bfloat16* __restrict__ v_in,   /* [T, 2, 256] */
    const uint8_t* __restrict__ seq_id,       /* [T] */
    float* __restrict__ r_out,                /* [T, 16, 256] pre-gate FP32 (optional) */
    __nv_bfloat16* __restrict__ o_out,        /* [T, 16, 256] gated output */
    float* __restrict__ lse_out,              /* [T, 16] optional */
    int T
) {
    int ph = (int)blockIdx.x;
    int i  = ph / 16;
    int hq = ph % 16;
    int hkv = hq >> 3;
    int d  = threadIdx.x;
    if (i >= T) return;

    uint8_t my_sid = seq_id[i];
    float qd = q4b_bf16_to_f32(q[(size_t)ph * 256u + (size_t)d]);
    const float scale = 0.0625f; /* 1 / sqrt(256) */
    float m_max = -1e30f, l_sum = 0.0f, o_acc = 0.0f;
    __shared__ float smem[256];

    for (int j = 0; j <= i; ++j) {
        if (seq_id[j] != my_sid) continue;
        size_t kv_off = ((size_t)j * 2u + (size_t)hkv) * 256u;
        float kd = q4b_bf16_to_f32(k_in[kv_off + d]);
        smem[d] = qd * kd;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (d < s) smem[d] += smem[d + s]; __syncthreads(); }
        float score = smem[0] * scale;
        float vd = q4b_bf16_to_f32(v_in[kv_off + d]);
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float pr = expf(score - m_new);
        l_sum = l_sum * alpha + pr;
        o_acc = o_acc * alpha + pr * vd;
        m_max = m_new;
        __syncthreads();
    }
    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    if (r_out != NULL) r_out[(size_t)ph * 256u + (size_t)d] = res;
    float g = q4b_sigmoid(q4b_bf16_to_f32(gate[(size_t)ph * 256u + (size_t)d]));
    o_out[(size_t)ph * 256u + (size_t)d] = q4b_f32_to_bf16(res * g);
    if (lse_out != NULL && d == 0) {
        lse_out[ph] = m_max + logf(fmaxf(l_sum, 1e-30f));
    }
}

/* Packed Online-Softmax Streaming lm_head Chunk Update (100% On-GPU, 0 B PCIe Logits!):
 *   Given Z_chunk [M_act, vn] (FP32) from cublasGemmEx, computes chunk max, updates running (m_max, l_sum),
 *   writes P_chunk [M_act, vn] = exp(Z - m_new) in BF16 for Tensor-Core backward W accumulation,
 *   captures exact z_tgt[m] and alpha_scale[m] = exp(m_old - m_new) to rescale acc_w[m, 2048]!
 *   Grid: M_act blocks, Block: 256. */
__global__ __launch_bounds__(256) void k_q4b_lm_chunk_online_softmax(
    const float* __restrict__ z_chunk,    /* [M_act, vn] */
    const int* __restrict__ tgt_toks,     /* [M_act] */
    int v0, int vn, int M_act,
    float* __restrict__ m_max_buf,        /* [M_act] in/out */
    float* __restrict__ l_sum_buf,        /* [M_act] in/out */
    float* __restrict__ z_tgt_buf,        /* [M_act] in/out */
    float* __restrict__ alpha_out,        /* [M_act] out */
    __nv_bfloat16* __restrict__ p_chunk   /* [M_act, vn] out */
) {
    int m = (int)blockIdx.x;
    if (m >= M_act) return;
    const int tid = threadIdx.x;
    const float* row = z_chunk + (size_t)m * (size_t)vn;
    __nv_bfloat16* prow = p_chunk + (size_t)m * (size_t)vn;

    float lmax = -1e30f;
    for (int j = tid; j < vn; j += 256) {
        float v = row[j];
        if (v > lmax) lmax = v;
    }
    __shared__ float s_red[256];
    s_red[tid] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_red[tid + s] > s_red[tid]) s_red[tid] = s_red[tid + s];
        __syncthreads();
    }
    float cmax = s_red[0];
    __syncthreads();
    float mold = m_max_buf[m];
    float mnew = fmaxf(mold, cmax);
    float alpha = (mold > -1e29f) ? expf(mold - mnew) : 0.0f;

    float csum = 0.0f;
    for (int j = tid; j < vn; j += 256) {
        float pv = expf(row[j] - mnew);
        prow[j] = q4b_f32_to_bf16(pv);
        csum += pv;
    }
    s_red[tid] = csum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        m_max_buf[m] = mnew;
        l_sum_buf[m] = l_sum_buf[m] * alpha + s_red[0];
        alpha_out[m] = alpha;
        int tgt = tgt_toks[m];
        if (tgt >= v0 && tgt < v0 + vn) {
            z_tgt_buf[m] = row[tgt - v0];
        }
    }
}

/* Rescale acc_w[m, d] *= alpha[m] and capture target row W_chunk[tgt - v0, d] into tgt_w[m, d] */
__global__ __launch_bounds__(256) void k_q4b_lm_rescale_and_capture_tgt(
    float* __restrict__ acc_w,            /* [M_act, 2048] */
    float* __restrict__ tgt_w,            /* [M_act, 2048] */
    const float* __restrict__ alpha_in,   /* [M_act] */
    const int* __restrict__ tgt_toks,     /* [M_act] */
    const __nv_bfloat16* __restrict__ w_chunk, /* [vn, 2048] */
    int v0, int vn, int M_act
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= M_act * 2048) return;
    int m = idx / 2048;
    int d = idx % 2048;
    acc_w[idx] = acc_w[idx] * alpha_in[m];
    int tgt = tgt_toks[m];
    if (tgt >= v0 && tgt < v0 + vn) {
        tgt_w[idx] = q4b_bf16_to_f32(w_chunk[(size_t)(tgt - v0) * 2048u + (size_t)d]);
    }
}

/* Finalize exact dL/dx_final [T, 2048] and scalar per-token loss [M_act] */
__global__ __launch_bounds__(256) void k_q4b_lm_finalize_grad(
    const float* __restrict__ acc_w,      /* [M_act, 2048] */
    const float* __restrict__ tgt_w,      /* [M_act, 2048] */
    const float* __restrict__ m_max_buf,  /* [M_act] */
    const float* __restrict__ l_sum_buf,  /* [M_act] */
    const float* __restrict__ z_tgt_buf,  /* [M_act] */
    const int* __restrict__ act_pos,      /* [M_act] token index in [0..T-1] */
    const float* __restrict__ act_wt,     /* [M_act] token weight (can be +/- for GRPO!) */
    float* __restrict__ d_grad_x,         /* [T, 2048] pre-zeroed */
    float* __restrict__ loss_per_tok,     /* [M_act] out */
    int M_act
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= M_act * 2048) return;
    int m = idx / 2048;
    int d = idx % 2048;
    float inv_l = 1.0f / fmaxf(l_sum_buf[m], 1e-30f);
    float wt = act_wt[m];
    int t = act_pos[m];
    d_grad_x[(size_t)t * 2048u + (size_t)d] = wt * (acc_w[idx] * inv_l - tgt_w[idx]);
    if (d == 0) {
        float lse = m_max_buf[m] + logf(fmaxf(l_sum_buf[m], 1e-30f));
        loss_per_tok[m] = wt * (lse - z_tgt_buf[m]);
    }
}

/* ============================================================================
 * WAVE B2 KERNELS: Exact Analytical 40-Layer Reverse-Mode Adjoints (l=39..0)
 * ============================================================================ */

/* Exact RMSNorm (1 + w) Backward: accumulates (if add_to_dx != 0) or writes dx [rows, total_dim] */
__global__ __launch_bounds__(256) void k_q4b_rmsnorm_1pw_bwd(
    const __nv_bfloat16* __restrict__ x,     /* [rows, total_dim] */
    const __nv_bfloat16* __restrict__ w,     /* [total_dim] */
    const float* __restrict__ dy,            /* [rows, total_dim] */
    float* __restrict__ dx,                  /* [rows, total_dim] */
    int total_dim, int group_size, float eps, int add_to_dx
) {
    int g_idx = (int)blockIdx.x;
    int num_groups = total_dim / group_size;
    int row = g_idx / num_groups;
    int grp = g_idx % num_groups;
    size_t base = (size_t)row * (size_t)total_dim + (size_t)grp * (size_t)group_size;
    int wbase = grp * group_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += 256) {
        float xv = q4b_bf16_to_f32(x[base + i]);
        sum_sq += xv * xv;
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s]; __syncthreads(); }
    float inv_rms = rsqrtf(smem[0] / (float)group_size + eps);
    __syncthreads();

    float dot_ux = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += 256) {
        float xv = q4b_bf16_to_f32(x[base + i]);
        float u = dy[base + i] * (1.0f + q4b_bf16_to_f32(w[wbase + i]));
        dot_ux += u * (xv * inv_rms);
    }
    smem[threadIdx.x] = dot_ux;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s]; __syncthreads(); }
    float mean_ux = smem[0] / (float)group_size;

    for (int i = threadIdx.x; i < group_size; i += 256) {
        float xv = q4b_bf16_to_f32(x[base + i]);
        float u = dy[base + i] * (1.0f + q4b_bf16_to_f32(w[wbase + i]));
        float g = inv_rms * (u - (xv * inv_rms) * mean_ux);
        dx[base + i] = add_to_dx ? (dx[base + i] + g) : g;
    }
}

/* Exact Hyper-Connection Inject Backward:
 *   H'[t,c,d] = H[t,c,d] + 2*sig(inj[t,c]/4) * B[t,d]
 *   Grid: T blocks, Block: 256. Computes d_blk [T, 2048] and d_hc_inj [T, 4]; d_hyper unchanged! */
__global__ __launch_bounds__(256) void k_q4b_hc_inject_bwd(
    const float* __restrict__ d_grad_hyper,       /* [T, 4, 2048] */
    const __nv_bfloat16* __restrict__ block_out,  /* [T, 2048] */
    const __nv_bfloat16* __restrict__ inj_logits, /* [T, 4] */
    float* __restrict__ d_grad_blk,               /* [T, 2048] out */
    float* __restrict__ d_grad_inj,               /* [T, 4] out */
    int T
) {
    int t = (int)blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    float s_sig[4], s_w[4];
    for (int c = 0; c < 4; ++c) {
        float sg = q4b_sigmoid(q4b_bf16_to_f32(inj_logits[t * 4 + c]) * 0.25f);
        s_sig[c] = sg;
        s_w[c]   = 2.0f * sg;
    }
    for (int d = tid; d < 2048; d += 256) {
        float gb = 0.0f;
        for (int c = 0; c < 4; ++c) {
            gb += s_w[c] * d_grad_hyper[((size_t)t * 4u + (size_t)c) * 2048u + (size_t)d];
        }
        d_grad_blk[(size_t)t * 2048u + (size_t)d] = gb;
    }
    __shared__ float s_red[256];
    for (int c = 0; c < 4; ++c) {
        float acc = 0.0f;
        for (int d = tid; d < 2048; d += 256) {
            acc += d_grad_hyper[((size_t)t * 4u + (size_t)c) * 2048u + (size_t)d]
                 * q4b_bf16_to_f32(block_out[(size_t)t * 2048u + (size_t)d]);
        }
        s_red[tid] = acc;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
        if (tid == 0) {
            d_grad_inj[t * 4 + c] = s_red[0] * 0.5f * s_sig[c] * (1.0f - s_sig[c]);
        }
        __syncthreads();
    }
}

/* Exact HC Mix Backward: x[t,d] = (1/4) * sum_c sig(up[t,c,d]) * hnorm[t,c,d] */
__global__ __launch_bounds__(256) void k_q4b_hc_mix_bwd(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ mix_up,
    const float* __restrict__ d_grad_x,
    float* __restrict__ d_grad_hnorm,
    float* __restrict__ d_grad_up,
    int T
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * 8192) return;
    int t = idx / 8192;
    int d = idx % 2048;
    float gx = d_grad_x[(size_t)t * 2048u + (size_t)d] * 0.25f;
    float sg = q4b_sigmoid(q4b_bf16_to_f32(mix_up[idx]));
    float hn = q4b_bf16_to_f32(h_norm[idx]);
    d_grad_hnorm[idx] = gx * sg;
    d_grad_up[idx]    = gx * hn * sg * (1.0f - sg);
}

/* Exact silu(x / 4) Backward */
__global__ __launch_bounds__(256) void k_q4b_silu_div_bwd(
    const __nv_bfloat16* __restrict__ pre_lo,
    float* __restrict__ d_grad_lo,
    int n, float div_by
) {
    int i = (int)blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float u = q4b_bf16_to_f32(pre_lo[i]) / div_by;
        d_grad_lo[i] = d_grad_lo[i] * (q4b_silu_grad(u) / div_by);
    }
}

/* Exact DeltaNet RMSNorm-Gated-Sigmoid Backward:
 *   y[h, d] = (x[h,d] * inv_rms) * w[d] * sig(z[h,d])
 *   Grid: T * 32, Block: 128. */
__global__ __launch_bounds__(128) void k_q4b_rmsnorm_gated_sigmoid_bwd(
    const float* __restrict__ x,          /* [T*32, 128] */
    const __nv_bfloat16* __restrict__ z,  /* [T*32, 128] */
    const __nv_bfloat16* __restrict__ w,  /* [128] */
    const float* __restrict__ dy,         /* [T*32, 128] */
    float* __restrict__ dx,               /* [T*32, 128] out */
    float* __restrict__ dz,               /* [T*32, 128] out */
    float eps
) {
    int row_h = (int)blockIdx.x;
    int d = threadIdx.x;
    size_t off = (size_t)row_h * 128u + (size_t)d;
    float xv = x[off];
    __shared__ float smem[128];
    smem[d] = xv * xv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (d < s) smem[d] += smem[d + s]; __syncthreads(); }
    float inv_rms = rsqrtf(smem[0] / 128.0f + eps);
    __syncthreads();
    float xhat = xv * inv_rms;
    float wd = q4b_bf16_to_f32(w[d]);
    float sg = q4b_sigmoid(q4b_bf16_to_f32(z[off]));
    float dyv = dy[off];

    dz[off] = dyv * (xhat * wd) * sg * (1.0f - sg);
    float u = dyv * wd * sg;
    smem[d] = u * xhat;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (d < s) smem[d] += smem[d + s]; __syncthreads(); }
    float mean_ux = smem[0] / 128.0f;
    dx[off] = inv_rms * (u - xhat * mean_ux);
}

/* Exact Gated DeltaNet Chunked Reverse-Mode Adjoint (0 division, 0 atomics, seq_id isolated!).
 * Launched 4 times (head_group = 0..3, 8 heads per wave -> 16 MiB S_chunk_8h scratch).
 * Grid: 8 blocks (local_h = 0..7 -> hv = head_group * 8 + local_h), Block: 128 threads. */
__global__ __launch_bounds__(128) void k_q4b_gated_deltanet_packed_bwd(
    const __nv_bfloat16* __restrict__ qkv,       /* [T, 8192] */
    const __nv_bfloat16* __restrict__ a_proj,    /* [T, 32] */
    const __nv_bfloat16* __restrict__ b_proj,    /* [T, 32] */
    const __nv_bfloat16* __restrict__ a_log,     /* [32] */
    const __nv_bfloat16* __restrict__ dt_bias,   /* [32] */
    const uint8_t* __restrict__ seq_id,          /* [T] */
    const float* __restrict__ S_ckpt,            /* [Q4B_DN_MAX_CHUNKS, 32, 128, 128] */
    const float* __restrict__ d_out,             /* [T, 32, 128] */
    float* __restrict__ S_chunk_8h,              /* [Q4B_DN_CHUNK, 8, 128, 128] pre-state scratch */
    float* __restrict__ dS_work_8h,              /* [8, 128, 128] running dS adjoint */
    float* __restrict__ dq_hv,                   /* [T, 32, 128] out (no atomics!) */
    float* __restrict__ dk_hv,                   /* [T, 32, 128] out (no atomics!) */
    float* __restrict__ d_qkv_out,               /* [T, 8192] writes dv directly to [4096 + hv*128] */
    float* __restrict__ da_out,                  /* [T, 32] out */
    float* __restrict__ db_out,                  /* [T, 32] out */
    int T, int head_group
) {
    const int lh = (int)blockIdx.x;
    const int hv = head_group * Q4B_DN_HEAD_GROUP + lh;
    if (hv >= 32) return;
    const int hk = hv >> 1;
    const int d  = threadIdx.x;

    float* dS = dS_work_8h + (size_t)lh * 16384u;
    for (int k = 0; k < 128; ++k) dS[k * 128 + d] = 0.0f;

    const float exp_alog = expf(q4b_bf16_to_f32(a_log[hv]));
    const float dtb = q4b_bf16_to_f32(dt_bias[hv]);
    const float inv_sqrt_128 = 0.08838834764831845f;

    __shared__ float sq[128], sk[128], s_red[128], s_do[128], s_del[128], s_ddel[128];
    const int n_chunks = (T + Q4B_DN_CHUNK - 1) / Q4B_DN_CHUNK;

    for (int ch = n_chunks - 1; ch >= 0; --ch) {
        const int t0 = ch * Q4B_DN_CHUNK;
        const int t1 = ((t0 + Q4B_DN_CHUNK) < T) ? (t0 + Q4B_DN_CHUNK) : T;
        const int clen = t1 - t0;

        /* 1. Load chunk-start S_ckpt[ch, hv] into local chunk step 0 and replay forward storing S_prev[step] */
        const float* ck_ptr = S_ckpt + (((size_t)ch * 32u + (size_t)hv) * 16384u);
        float* S_cur = S_chunk_8h + ((size_t)0u * (size_t)Q4B_DN_HEAD_GROUP + (size_t)lh) * 16384u;
        for (int k = 0; k < 128; ++k) S_cur[k * 128 + d] = ck_ptr[k * 128 + d];
        __syncthreads();

        for (int step = 0; step < clen; ++step) {
            int t = t0 + step;
            float* S_prev = S_chunk_8h + ((size_t)step * (size_t)Q4B_DN_HEAD_GROUP + (size_t)lh) * 16384u;
            if (step > 0 && seq_id[t] != seq_id[t - 1]) {
                for (int k = 0; k < 128; ++k) S_prev[k * 128 + d] = 0.0f;
                __syncthreads();
            }
            if (step + 1 < clen) {
                float* S_next = S_chunk_8h + ((size_t)(step + 1) * (size_t)Q4B_DN_HEAD_GROUP + (size_t)lh) * 16384u;
                const __nv_bfloat16* row = qkv + (size_t)t * 8192u;
                float kv = q4b_bf16_to_f32(row[2048 + hk * 128 + d]);
                float vv = q4b_bf16_to_f32(row[4096 + hv * 128 + d]);
                s_red[d] = kv * kv;
                __syncthreads();
                for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
                sk[d] = kv * rsqrtf(s_red[0] + 1e-6f);
                __syncthreads();
                float g = -exp_alog * q4b_softplus(q4b_bf16_to_f32(a_proj[t * 32 + hv]) + dtb);
                float decay = expf(g);
                float beta = q4b_sigmoid(q4b_bf16_to_f32(b_proj[t * 32 + hv]));
                float kv_mem = 0.0f;
                for (int k = 0; k < 128; ++k) kv_mem += (S_prev[k * 128 + d] * decay) * sk[k];
                float delta_d = (vv - kv_mem) * beta;
                for (int k = 0; k < 128; ++k) {
                    S_next[k * 128 + d] = S_prev[k * 128 + d] * decay + sk[k] * delta_d;
                }
                __syncthreads();
            }
        }

        /* 2. Reverse-time exact adjoint sweep across step = clen-1 down to 0 */
        for (int step = clen - 1; step >= 0; --step) {
            int t = t0 + step;
            /* If next token t+1 belonged to a DIFFERENT sequence, dS coming from t+1 is strictly 0! */
            if (t + 1 < T && seq_id[t + 1] != seq_id[t]) {
                for (int k = 0; k < 128; ++k) dS[k * 128 + d] = 0.0f;
                __syncthreads();
            }
            const float* S_prev = S_chunk_8h + ((size_t)step * (size_t)Q4B_DN_HEAD_GROUP + (size_t)lh) * 16384u;
            const __nv_bfloat16* row = qkv + (size_t)t * 8192u;
            float qv = q4b_bf16_to_f32(row[hk * 128 + d]);
            float kv = q4b_bf16_to_f32(row[2048 + hk * 128 + d]);
            float vv = q4b_bf16_to_f32(row[4096 + hv * 128 + d]);

            s_red[d] = qv * qv;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
            float rq = rsqrtf(s_red[0] + 1e-6f);
            sq[d] = qv * rq * inv_sqrt_128;
            __syncthreads();

            s_red[d] = kv * kv;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
            float rk = rsqrtf(s_red[0] + 1e-6f);
            sk[d] = kv * rk;
            __syncthreads();

            float a_in = q4b_bf16_to_f32(a_proj[t * 32 + hv]) + dtb;
            float g = -exp_alog * q4b_softplus(a_in);
            float decay = expf(g);
            float beta = q4b_sigmoid(q4b_bf16_to_f32(b_proj[t * 32 + hv]));
            float sig_a = q4b_sigmoid(a_in);

            float kv_mem = 0.0f;
            for (int k = 0; k < 128; ++k) kv_mem += (S_prev[k * 128 + d] * decay) * sk[k];
            float diff_d = vv - kv_mem;
            float delta_d = diff_d * beta;
            s_del[d] = delta_d;
            float do_d = d_out[((size_t)t * 32u + (size_t)hv) * 128u + (size_t)d];
            s_do[d] = do_d;
            __syncthreads();

            /* dS_tot = dS + sq * do^T; also compute d_delta_d = sum_k dS_tot[k,d] * sk[k] */
            float d_delta_d = 0.0f;
            for (int k = 0; k < 128; ++k) {
                float ds_kd = dS[k * 128 + d] + sq[k] * do_d;
                dS[k * 128 + d] = ds_kd;
                d_delta_d += ds_kd * sk[k];
            }
            s_ddel[d] = d_delta_d;
            /* dv = beta * d_delta, dm = -beta * d_delta */
            d_qkv_out[(size_t)t * 8192u + 4096u + (size_t)hv * 128u + (size_t)d] = beta * d_delta_d;

            /* db = (sum_d d_delta_d * diff_d) * beta * (1 - beta) */
            s_red[d] = d_delta_d * diff_d;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
            if (d == 0) db_out[t * 32 + hv] = s_red[0] * beta * (1.0f - beta);
            __syncthreads();

            /* Thread d computes row d of dq_norm = sum_j S_t[d, j] * do[j] AND
             * row d of dk_norm = sum_j dS_tot[d, j] * delta[j] + sum_j S_dec[d, j] * (-beta * d_delta[j])! */
            float dq_norm_d = 0.0f;
            float dk_norm_d = 0.0f;
            float sk_d = sk[d];
            for (int j = 0; j < 128; ++j) {
                float s_dec_dj = S_prev[d * 128 + j] * decay;
                float s_t_dj   = s_dec_dj + sk_d * s_del[j];
                dq_norm_d += s_t_dj * s_do[j];
                dk_norm_d += dS[d * 128 + j] * s_del[j] - s_dec_dj * (beta * s_ddel[j]);
            }

            /* L2-norm backward for q and k */
            s_red[d] = dq_norm_d * sq[d];
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
            float dot_dq_sq = s_red[0];
            dq_hv[((size_t)t * 32u + (size_t)hv) * 128u + (size_t)d] = rq * inv_sqrt_128 * dq_norm_d - (rq * rq) * dot_dq_sq * qv;
            __syncthreads();

            s_red[d] = dk_norm_d * sk[d];
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
            float dot_dk_sk = s_red[0];
            dk_hv[((size_t)t * 32u + (size_t)hv) * 128u + (size_t)d] = rk * dk_norm_d - (rk * rk) * dot_dk_sk * kv;
            __syncthreads();

            /* Update dS_dec = dS_tot + sk * (-beta * d_delta)^T, compute d_decay = <dS_dec, S_prev>, and dS = decay * dS_dec */
            float dm_d = -beta * d_delta_d;
            float d_dec_col = 0.0f;
            for (int k = 0; k < 128; ++k) {
                float ds_dec_kd = dS[k * 128 + d] + sk[k] * dm_d;
                d_dec_col += ds_dec_kd * S_prev[k * 128 + d];
                dS[k * 128 + d] = ds_dec_kd * decay;
            }
            s_red[d] = d_dec_col;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
            if (d == 0) {
                da_out[t * 32 + hv] = (s_red[0] * decay) * (-exp_alog) * sig_a;
            }
            __syncthreads();
        }
    }
}

/* Sum paired (2*hk, 2*hk+1) DeltaNet Q and K gradients into d_qkv [T, 8192] with 0 atomics */
__global__ __launch_bounds__(256) void k_q4b_deltanet_merge_qk_pairs(
    const float* __restrict__ dq_hv,
    const float* __restrict__ dk_hv,
    float* __restrict__ d_qkv,
    int T
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * 2048) return;
    int t = idx / 2048;
    int rem = idx % 2048;
    int hk = rem / 128;
    int d  = rem % 128;
    size_t h0 = ((size_t)t * 32u + (size_t)(hk * 2)) * 128u + (size_t)d;
    size_t h1 = ((size_t)t * 32u + (size_t)(hk * 2 + 1)) * 128u + (size_t)d;
    d_qkv[(size_t)t * 8192u + (size_t)rem]         = dq_hv[h0] + dq_hv[h1];
    d_qkv[(size_t)t * 8192u + 2048u + (size_t)rem] = dk_hv[h0] + dk_hv[h1];
}

/* Packed Causal Conv1d + SiLU Backward (0 atomics, exact seq_id isolation).
 * Grid: (C + 255) / 256, Block: 256. */
__global__ __launch_bounds__(256) void k_q4b_causal_conv1d_packed_bwd(
    const __nv_bfloat16* __restrict__ x_pre,  /* [T, C] pre-conv input */
    const __nv_bfloat16* __restrict__ w,      /* [C, 4] */
    const uint8_t* __restrict__ seq_id,       /* [T] */
    const float* __restrict__ dy,             /* [T, C] grad post-silu */
    float* __restrict__ dx_out,               /* [T, C] grad pre-conv */
    int T, int C
) {
    int c = (int)blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float w0 = q4b_bf16_to_f32(w[(size_t)c * 4u + 0u]);
    float w1 = q4b_bf16_to_f32(w[(size_t)c * 4u + 1u]);
    float w2 = q4b_bf16_to_f32(w[(size_t)c * 4u + 2u]);
    float w3 = q4b_bf16_to_f32(w[(size_t)c * 4u + 3u]);

    /* Reverse pass maintaining the 3 future du values (du[t+1], du[t+2], du[t+3]) in registers! */
    float du_p1 = 0.0f, du_p2 = 0.0f, du_p3 = 0.0f;
    uint8_t next_sid = 255u;
    for (int t = T - 1; t >= 0; --t) {
        uint8_t sid = seq_id[t];
        if (t == T - 1 || sid != next_sid) {
            du_p1 = 0.0f; du_p2 = 0.0f; du_p3 = 0.0f;
            next_sid = sid;
        }
        float x0 = q4b_bf16_to_f32(x_pre[(size_t)t * (size_t)C + (size_t)c]);
        float xm1 = (t >= 1 && seq_id[t - 1] == sid) ? q4b_bf16_to_f32(x_pre[(size_t)(t - 1) * (size_t)C + (size_t)c]) : 0.0f;
        float xm2 = (t >= 2 && seq_id[t - 2] == sid) ? q4b_bf16_to_f32(x_pre[(size_t)(t - 2) * (size_t)C + (size_t)c]) : 0.0f;
        float xm3 = (t >= 3 && seq_id[t - 3] == sid) ? q4b_bf16_to_f32(x_pre[(size_t)(t - 3) * (size_t)C + (size_t)c]) : 0.0f;
        float u_t = xm3 * w0 + xm2 * w1 + xm1 * w2 + x0 * w3;
        float du_t = dy[(size_t)t * (size_t)C + (size_t)c] * q4b_silu_grad(u_t);
        dx_out[(size_t)t * (size_t)C + (size_t)c] = du_t * w3 + du_p1 * w2 + du_p2 * w1 + du_p3 * w0;
        du_p3 = du_p2; du_p2 = du_p1; du_p1 = du_t;
    }
}

/* GQA Output Gate Backward + Flash D[i, hq] = <dR, R> Precompute.
 * Grid: T * 16, Block: 256. */
__global__ __launch_bounds__(256) void k_q4b_gqa_gate_bwd_and_D(
    const float* __restrict__ r_in,            /* [T, 16, 256] pre-gate attn FP32 */
    const __nv_bfloat16* __restrict__ gate,    /* [T, 16, 256] */
    const float* __restrict__ d_out,           /* [T, 16, 256] */
    float* __restrict__ d_r_out,               /* [T, 16, 256] */
    float* __restrict__ d_gate_out,            /* [T, 16, 256] */
    float* __restrict__ D_out                  /* [T, 16] */
) {
    int ph = (int)blockIdx.x;
    int d  = threadIdx.x;
    size_t off = (size_t)ph * 256u + (size_t)d;
    float rv = r_in[off];
    float sg = q4b_sigmoid(q4b_bf16_to_f32(gate[off]));
    float dov = d_out[off];
    float drv = dov * sg;
    d_r_out[off]    = drv;
    d_gate_out[off] = dov * rv * sg * (1.0f - sg);

    __shared__ float smem[256];
    smem[d] = drv * rv;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (d < s) smem[d] += smem[d + s]; __syncthreads(); }
    if (d == 0) D_out[ph] = smem[0];
}

/* Flash-Style Packed GQA Backward dQ (0 atomics, 0 O(T^2) VRAM). Grid: T * 16, Block: 256. */
__global__ __launch_bounds__(256) void k_q4b_gqa_attn_packed_bwd_dq(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ d_r,
    const float* __restrict__ lse,
    const float* __restrict__ D_in,
    const uint8_t* __restrict__ seq_id,
    float* __restrict__ dq_out,
    int T
) {
    int ph = (int)blockIdx.x;
    int i  = ph / 16;
    int hq = ph % 16;
    int hkv = hq >> 3;
    int d  = threadIdx.x;
    if (i >= T) return;

    uint8_t my_sid = seq_id[i];
    const float scale = 0.0625f;
    float qd  = q4b_bf16_to_f32(q[(size_t)ph * 256u + (size_t)d]);
    float drd = d_r[(size_t)ph * 256u + (size_t)d];
    float lsei = lse[ph];
    float Di   = D_in[ph];
    float dq_acc = 0.0f;
    __shared__ float sm1[256], sm2[256];

    for (int j = 0; j <= i; ++j) {
        if (seq_id[j] != my_sid) continue;
        size_t kv_off = ((size_t)j * 2u + (size_t)hkv) * 256u;
        float kd = q4b_bf16_to_f32(k_in[kv_off + d]);
        float vd = q4b_bf16_to_f32(v_in[kv_off + d]);
        sm1[d] = qd * kd;
        sm2[d] = drd * vd;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (d < s) { sm1[d] += sm1[d + s]; sm2[d] += sm2[d + s]; }
            __syncthreads();
        }
        float p  = expf(sm1[0] * scale - lsei);
        float ds = p * (sm2[0] - Di) * scale;
        dq_acc += ds * kd;
        __syncthreads();
    }
    dq_out[(size_t)ph * 256u + (size_t)d] = dq_acc;
}

/* Flash-Style Packed GQA Backward dK, dV (0 atomics, 0 O(T^2) VRAM). Grid: T * 2, Block: 256. */
__global__ __launch_bounds__(256) void k_q4b_gqa_attn_packed_bwd_dkv(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ d_r,
    const float* __restrict__ lse,
    const float* __restrict__ D_in,
    const uint8_t* __restrict__ seq_id,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int T
) {
    int jh = (int)blockIdx.x;
    int j   = jh / 2;
    int hkv = jh % 2;
    int d   = threadIdx.x;
    if (j >= T) return;

    uint8_t my_sid = seq_id[j];
    const float scale = 0.0625f;
    size_t kv_off = (size_t)jh * 256u + (size_t)d;
    float kd = q4b_bf16_to_f32(k_in[kv_off]);
    float vd = q4b_bf16_to_f32(v_in[kv_off]);
    float dk_acc = 0.0f, dv_acc = 0.0f;
    __shared__ float sm1[256], sm2[256];

    int hq0 = hkv * 8;
    for (int i = j; i < T; ++i) {
        if (seq_id[i] != my_sid) break; /* Packed sequences are contiguous! */
        for (int g = 0; g < 8; ++g) {
            int ph = i * 16 + (hq0 + g);
            float qd  = q4b_bf16_to_f32(q[(size_t)ph * 256u + (size_t)d]);
            float drd = d_r[(size_t)ph * 256u + (size_t)d];
            sm1[d] = qd * kd;
            sm2[d] = drd * vd;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (d < s) { sm1[d] += sm1[d + s]; sm2[d] += sm2[d + s]; }
                __syncthreads();
            }
            float p  = expf(sm1[0] * scale - lse[ph]);
            float ds = p * (sm2[0] - D_in[ph]) * scale;
            dv_acc += p * drd;
            dk_acc += ds * qd;
            __syncthreads();
        }
    }
    dk_out[kv_off] = dk_acc;
    dv_out[kv_off] = dv_acc;
}

/* Re-interleave (dQ_raw [T,16,256], dGate [T,16,256]) -> dQG [T, 8192] */
__global__ __launch_bounds__(256) void k_q4b_merge_q_gate_bwd(
    const float* __restrict__ dq_raw,
    const float* __restrict__ dgate,
    float* __restrict__ dqg_out,
    int T
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * 4096) return;
    int d = idx % 256;
    int bh = idx / 256;
    size_t dst = (size_t)bh * 512u;
    dqg_out[dst + d]       = dq_raw[idx];
    dqg_out[dst + 256 + d] = dgate[idx];
}

/* Shared Expert + MoE Combine Backward: out[t,d] = moe_acc[t,d] + sig(sh_gate[t]) * sh_out[t,d] */
__global__ __launch_bounds__(256) void k_q4b_moe_combine_shared_bwd(
    const float* __restrict__ d_blk,
    const __nv_bfloat16* __restrict__ sh_out,
    const __nv_bfloat16* __restrict__ sh_gate,
    float* __restrict__ d_sh_out,
    float* __restrict__ d_sh_gate,
    int T
) {
    int t = (int)blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    float sg = q4b_sigmoid(q4b_bf16_to_f32(sh_gate[t]));
    float acc = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        size_t off = (size_t)t * 2048u + (size_t)d;
        float db = d_blk[off];
        d_sh_out[off] = db * sg;
        acc += db * q4b_bf16_to_f32(sh_out[off]);
    }
    __shared__ float s_red[256];
    s_red[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    if (tid == 0) {
        d_sh_gate[t] = s_red[0] * sg * (1.0f - sg);
    }
}

/* Shared Expert SwiGLU Backward: act = silu(g) * u */
__global__ __launch_bounds__(256) void k_q4b_swiglu_sep_bwd(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    const float* __restrict__ d_act,
    float* __restrict__ dg_out,
    float* __restrict__ du_out,
    int n
) {
    int i = (int)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float gv = q4b_bf16_to_f32(g_in[i]);
    float uv = q4b_bf16_to_f32(u_in[i]);
    float da = d_act[i];
    dg_out[i] = da * uv * q4b_silu_grad(gv);
    du_out[i] = da * q4b_silu(gv);
}

/* Routed MoE Chunked SwiGLU Backward: gu[m, 0..inter-1] = g, gu[m, inter..2*inter-1] = u */
__global__ __launch_bounds__(256) void k_q4b_swiglu_chunked_bwd(
    const __nv_bfloat16* __restrict__ gu_in,
    const float* __restrict__ d_act,
    float* __restrict__ dgu_out,
    int M, int inter
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= M * inter) return;
    int m = idx / inter;
    int j = idx % inter;
    size_t row = (size_t)m * (size_t)(2 * inter);
    float gv = q4b_bf16_to_f32(gu_in[row + j]);
    float uv = q4b_bf16_to_f32(gu_in[row + inter + j]);
    float da = d_act[idx];
    dgu_out[row + j]         = da * uv * q4b_silu_grad(gv);
    dgu_out[row + inter + j] = da * q4b_silu(gv);
}

/* Routed MoE single-expert gather d_blk -> d_exp_out_grad [M, 2048] and compute d_wt[m] = <d_blk[tok], exp_out[m]> */
__global__ __launch_bounds__(256) void k_q4b_moe_exp_grad_and_dw(
    const float* __restrict__ d_blk,
    const __nv_bfloat16* __restrict__ exp_out,
    const int* __restrict__ ids,
    const float* __restrict__ wts,
    float* __restrict__ d_exp_out,
    float* __restrict__ d_wt_out,
    int M
) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int tok = ids[m];
    float wt = wts[m];
    float acc = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        float db = d_blk[(size_t)tok * 2048u + (size_t)d];
        float eo = q4b_bf16_to_f32(exp_out[(size_t)m * 2048u + (size_t)d]);
        d_exp_out[(size_t)m * 2048u + (size_t)d] = db * wt;
        acc += db * eo;
    }
    __shared__ float s_red[256];
    s_red[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    if (tid == 0) d_wt_out[m] = s_red[0];
}

/* Scatter-add routed expert dx [M, 2048] back into d_grad_x [T, 2048].
 * Since `ids[0..M-1]` for a single expert e are STRICTLY DISTINCT token indices, ZERO atomics needed! */
__global__ __launch_bounds__(256) void k_q4b_scatter_add_distinct_f32(
    const float* __restrict__ src,
    const int* __restrict__ ids,
    float* __restrict__ dst,
    int M, int dim
) {
    int idx = (int)blockIdx.x * 256 + threadIdx.x;
    if (idx >= M * dim) return;
    int m = idx / dim;
    int d = idx % dim;
    size_t dst_off = (size_t)ids[m] * (size_t)dim + (size_t)d;
    dst[dst_off] = dst[dst_off] + src[idx];
}

/* Exact Top-8 Renormalized Softmax Router Backward:
 *   Since w_k = softmax(r)[e_k] / sum_{j in top8} softmax(r)[e_j] = softmax({r[e_j] : j in top8})_k,
 *   the exact Jacobian is: dL/dr[e_k] = w_k * (dw_k - sum_j w_j * dw_j), and 0 for all e not in top8!
 *   Grid: T blocks, Block: 256. */
__global__ __launch_bounds__(256) void k_q4b_moe_router_top8_bwd(
    const float* __restrict__ router_logits, /* [T, 256] */
    const int16_t* __restrict__ top8_e,      /* [T, 8] */
    const float* __restrict__ d_top8_w,      /* [T, 8] */
    float* __restrict__ d_router_out,        /* [T, 256] */
    int T
) {
    int t = (int)blockIdx.x;
    if (t >= T) return;
    int e = threadIdx.x; /* 0..255 */
    d_router_out[(size_t)t * 256u + (size_t)e] = 0.0f;
    __syncthreads();
    if (e == 0) {
        int eids[8];
        float rvals[8], wts[8], dws[8];
        float rmax = -1e30f;
        for (int k = 0; k < 8; ++k) {
            int ek = (int)top8_e[t * 8 + k];
            eids[k] = ek;
            dws[k]  = d_top8_w[t * 8 + k];
            rvals[k] = (ek >= 0 && ek < 256) ? router_logits[(size_t)t * 256u + (size_t)ek] : -1e30f;
            if (ek >= 0 && ek < 256 && rvals[k] > rmax) rmax = rvals[k];
        }
        float s = 0.0f;
        for (int k = 0; k < 8; ++k) {
            wts[k] = (eids[k] >= 0 && eids[k] < 256) ? expf(rvals[k] - rmax) : 0.0f;
            s += wts[k];
        }
        float inv_s = 1.0f / fmaxf(s, 1e-30f);
        float dot_w_dw = 0.0f;
        for (int k = 0; k < 8; ++k) {
            wts[k] *= inv_s;
            dot_w_dw += wts[k] * dws[k];
        }
        for (int k = 0; k < 8; ++k) {
            int ek = eids[k];
            if (ek >= 0 && ek < 256) {
                d_router_out[(size_t)t * 256u + (size_t)ek] = wts[k] * (dws[k] - dot_w_dw);
            }
        }
    }
}

/* ============================================================================
 * WAVE B3 KERNELS: Global Grad L2 Norm, Fused FP32 AdamW (N4 Full-H32 + SR), SC-049
 * ============================================================================ */

__global__ __launch_bounds__(256) void k_q4b_grad_norm_sq_stage1(
    const float* __restrict__ g,
    float* __restrict__ partial_out,
    size_t n
) {
    size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    size_t stride = (size_t)gridDim.x * 256u;
    float acc = 0.0f;
    for (size_t i = idx; i < n; i += stride) {
        float v = g[i];
        acc += v * v;
    }
    __shared__ float sm[256];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) partial_out[blockIdx.x] = sm[0];
}

__global__ __launch_bounds__(256) void k_q4b_grad_norm_sq_stage2(
    const float* __restrict__ partial_in,
    float* __restrict__ out_norm,
    int n_blocks
) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_blocks; i += 256) acc += partial_in[i];
    __shared__ float sm[256];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) out_norm[0] = sqrtf(fmaxf(sm[0], 0.0f));
}

/* Fused On-GPU FP32 AdamW on N4 Full-H32 Shadow Master + APEX-100 Stochastic Rounding -> FP16 Slab!
 * Zeroes grad_accum in-place after stepping (0 cudaMemset!). */
__global__ __launch_bounds__(256) void k_q4b_adamw_n4_step_sr(
    float* __restrict__ w_f32,          /* [N] N4 Full-H32 FP32 master */
    float* __restrict__ m_f32,          /* [N] AdamW 1st moment */
    float* __restrict__ v_f32,          /* [N] AdamW 2nd moment */
    float* __restrict__ g_acc,          /* [N] accumulated grads (zeroed in-place!) */
    __half* __restrict__ w_f16,         /* [N] outer hot-swap FP16 slab */
    const float* __restrict__ d_gnorm,  /* [1] global L2 norm */
    size_t n,
    float inv_accum,
    float grad_clip,
    float lr,
    float weight_decay,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_bc2,
    float eps,
    uint32_t step_seed
) {
    size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i >= n) return;
    float gnorm = d_gnorm[0] * inv_accum;
    float clip_scale = (grad_clip > 0.0f && gnorm > grad_clip) ? (grad_clip / gnorm) : 1.0f;
    float g = g_acc[i] * inv_accum * clip_scale;
    g_acc[i] = 0.0f;
    if (!isfinite(g)) return;

    float m = beta1 * m_f32[i] + (1.0f - beta1) * g;
    float v = beta2 * v_f32[i] + (1.0f - beta2) * (g * g);
    m_f32[i] = m;
    v_f32[i] = v;

    float m_hat = m * inv_bc1;
    float v_hat = v * inv_bc2;
    float w = w_f32[i];
    w = w * (1.0f - lr * weight_decay) - lr * (m_hat / (sqrtf(v_hat) + eps));
    w_f32[i] = w;
    uint16_t hbits = q4t1_f32_to_f16_sr_bits(w, (uint32_t)i, step_seed);
    memcpy(w_f16 + i, &hbits, 2u);
}

/* ============================================================================
 * MLR2 Full-Depth 40-Layer Manager & Exact 40-Layer Trainer State
 * ============================================================================ */

struct MloraV2Manager {
    bool               active;
    SsHwm1MloraV2Hdr64 hdr;
    __half*            d_payload;       /* Outer FP16 slab (25.94 MiB at R=16) */
    uint32_t*          d_xor_backup;    /* Involutory N5 XOR backup (25.94 MiB) */
    uint8_t*           h_pinned_stage;  /* Pinned host DMA staging */
    float*             d_z_tmp;         /* [Q4B_MAX_T * Q4B_MLORA2_MAX_RANK] small-T LoRA scratch */
    size_t             cap_bytes;
    double             last_hotswap_ms;
    uint64_t           site_nonzero_mask[Q4B_MLORA2_SITES];

    void init_zero(void) { memset(this, 0, sizeof(*this)); }

    size_t site_elem_offset(int layer, int site) const {
        return (size_t)layer * q4b_layer_total_elems((int)hdr.rank)
             + q4b_site_offset_in_layer(site, (int)hdr.rank);
    }

    void mark_site_active(int layer, int site) {
        if (layer >= 0 && layer < 64 && site >= 0 && site < Q4B_MLORA2_SITES) {
            site_nonzero_mask[site] |= (1ULL << (unsigned)layer);
        }
    }

    void refresh_nonzero_mask_host(const uint8_t* payload, const SsHwm1MloraV2Hdr64* h) {
        for (int s = 0; s < Q4B_MLORA2_SITES; ++s) site_nonzero_mask[s] = 0ULL;
        if (!payload || !h) return;
        const uint16_t* p16 = (const uint16_t*)payload;
        for (uint32_t l = 0u; l < h->num_layers && l < 64u; ++l) {
            for (int s = 0; s < Q4B_MLORA2_SITES; ++s) {
                size_t off = (size_t)l * q4b_layer_total_elems((int)h->rank) + q4b_site_offset_in_layer(s, (int)h->rank);
                size_t a_el = q4b_site_a_elems(s, (int)h->rank);
                size_t b_el = q4b_site_b_elems(s, (int)h->rank);
                const uint16_t* b16 = p16 + off + a_el;
                uint16_t any = 0u;
                for (size_t i = 0u; i < b_el; ++i) {
                    any |= (uint16_t)(b16[i] & 0x7FFFu);
                    if (any != 0u) break;
                }
                if (any != 0u) site_nonzero_mask[s] |= (1ULL << l);
            }
        }
    }

    bool ensure_vram(size_t need_bytes, cudaStream_t stream) {
        if (need_bytes == 0u || need_bytes > Q4B_MLORA2_MAX_BYTES) return false;
        if (cap_bytes < need_bytes) {
            if (d_payload) cudaFree(d_payload);
            if (d_xor_backup) cudaFree(d_xor_backup);
            if (h_pinned_stage) cudaFreeHost(h_pinned_stage);
            size_t alloc_b = (need_bytes + 255u) & ~255ULL;
            if (cudaMalloc(&d_payload, alloc_b) != cudaSuccess) return false;
            if (cudaMalloc(&d_xor_backup, alloc_b) != cudaSuccess) return false;
            if (cudaHostAlloc(&h_pinned_stage, alloc_b, cudaHostAllocDefault) != cudaSuccess) return false;
            size_t nw = alloc_b / 4u;
            k_q4b_zero_f32<<<(unsigned int)((nw + 255u) / 256u), 256, 0, stream>>>((float*)d_payload, nw);
            k_q4b_zero_f32<<<(unsigned int)((nw + 255u) / 256u), 256, 0, stream>>>((float*)d_xor_backup, nw);
            cap_bytes = alloc_b;
        }
        if (!d_z_tmp) {
            if (cudaMalloc(&d_z_tmp, (size_t)Q4B_MAX_T * (size_t)Q4B_MLORA2_MAX_RANK * sizeof(float)) != cudaSuccess) return false;
        }
        return true;
    }

    bool init_fresh(int rank, float alpha, uint32_t seed, cudaStream_t stream) {
        if (rank < 4 || rank > Q4B_MLORA2_MAX_RANK) return false;
        size_t n_params = 40u * q4b_layer_total_elems(rank);
        size_t n_bytes  = n_params * 2u;
        if (!ensure_vram(n_bytes, stream)) return false;

        memset(&hdr, 0, sizeof(hdr));
        memcpy(hdr.magic, "HWM1", 4u);
        memcpy(hdr.submagic, "MLR2", 4u);
        memcpy(hdr.daat, "DAAT", 4u);
        hdr.version = 2u;
        hdr.num_layers = 40u;
        hdr.dim = 2048u;
        hdr.rank = (uint32_t)rank;
        hdr.sites = Q4B_MLORA2_SITES;
        hdr.scale = alpha / (float)rank;
        hdr.payload_bytes = (uint32_t)n_bytes;
        hdr.params_count = (uint32_t)n_params;
        hdr.epoch = 0u;
        hdr.flags = 7u;

        /* Standard LoRA initialization: A ~ deterministic Kaiming uniform (zero-LUT SplitMix64), B = 0! */
        uint16_t* p16 = (uint16_t*)h_pinned_stage;
        memset(p16, 0, n_bytes);
        uint64_t rng = ((uint64_t)seed << 32u) ^ 0x9E3779B97F4A7C15ULL;
        for (int l = 0; l < 40; ++l) {
            for (int s = 0; s < Q4B_MLORA2_SITES; ++s) {
                int in_d = q4b_site_in_dim(s);
                float lim = sqrtf(1.0f / (float)in_d);
                size_t off = site_elem_offset(l, s);
                size_t a_el = q4b_site_a_elems(s, rank);
                for (size_t i = 0u; i < a_el; ++i) {
                    rng = q4t1_mix64(rng + i + 1u, 0xBF58476D1CE4E5B9ULL);
                    float u = ((float)((uint32_t)(rng >> 40u)) * (1.0f / 8388608.0f)) - 1.0f;
                    __half hv = __float2half(u * lim);
                    uint16_t bits = 0u;
                    memcpy(&bits, &hv, 2u);
                    p16[off + i] = bits;
                }
            }
        }
        hdr.imp3_mac32 = q4b_compute_v2_mac32(&hdr, h_pinned_stage, MLORA_IMP3_KEY);
        cudaMemcpyAsync(d_payload, h_pinned_stage, n_bytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_xor_backup, d_payload, n_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaStreamSynchronize(stream);
        refresh_nonzero_mask_host(h_pinned_stage, &hdr);
        active = true;
        return true;
    }

    bool mount_from_file(const char* path, cudaStream_t stream) {
        FILE* fp = fopen(path, "rb");
        if (!fp) return false;
        SsHwm1MloraV2Hdr64 h;
        if (fread(&h, 1, sizeof(h), fp) != sizeof(h)) { fclose(fp); return false; }
        if (h.payload_bytes == 0u || h.payload_bytes > Q4B_MLORA2_MAX_BYTES) { fclose(fp); return false; }
        if (!ensure_vram(h.payload_bytes, stream)) { fclose(fp); return false; }
        if (fread(h_pinned_stage, 1, h.payload_bytes, fp) != h.payload_bytes) { fclose(fp); return false; }
        fclose(fp);
        if (!q4b_verify_v2_header_and_payload(&h, h_pinned_stage, MLORA_IMP3_KEY)) return false;

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, stream);
        cudaMemcpyAsync(d_payload, h_pinned_stage, h.payload_bytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_xor_backup, d_payload, h.payload_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        hdr = h;
        refresh_nonzero_mask_host(h_pinned_stage, &hdr);
        active = true;
        last_hotswap_ms = (double)ms;
        return true;
    }

    bool unmount_n5_xor(cudaStream_t stream) {
        if (!active || !d_payload || !d_xor_backup) { active = false; return true; }
        size_t nw = (size_t)hdr.payload_bytes / 4u;
        kernel_mlora_n5_xor_u32<<<(unsigned int)((nw + 255u) / 256u), 256, 0, stream>>>((uint32_t*)d_payload, d_xor_backup, nw);
        cudaStreamSynchronize(stream);
        for (int s = 0; s < Q4B_MLORA2_SITES; ++s) site_nonzero_mask[s] = 0ULL;
        active = false;
        return true;
    }

    bool save_to_file(const char* path, cudaStream_t stream) {
        if (!active || !d_payload || hdr.payload_bytes == 0u) return false;
        cudaMemcpyAsync(h_pinned_stage, d_payload, hdr.payload_bytes, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        hdr.epoch += 1u;
        hdr.imp3_mac32 = q4b_compute_v2_mac32(&hdr, h_pinned_stage, MLORA_IMP3_KEY);
        FILE* fp = fopen(path, "wb");
        if (!fp) return false;
        int ok = (fwrite(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr))
              && (fwrite(h_pinned_stage, 1, hdr.payload_bytes, fp) == hdr.payload_bytes);
        fclose(fp);
        return ok != 0;
    }

    void apply_site_bf16(int layer, int site, const __nv_bfloat16* d_in, __nv_bfloat16* d_out, int T, cudaStream_t stream) const {
        if (!active || !d_payload || T <= 0 || T > Q4B_MAX_T) return;
        if (layer < 0 || layer >= 40 || site < 0 || site >= Q4B_MLORA2_SITES) return;
        if (((site_nonzero_mask[site] >> (unsigned)layer) & 1ULL) == 0ULL) return;
        const int R   = (int)hdr.rank;
        const int In  = q4b_site_in_dim(site);
        const int Out = q4b_site_out_dim(site);
        size_t off = site_elem_offset(layer, site);
        const __half* A = d_payload + off;
        const __half* B = A + q4b_site_a_elems(site, R);
        k_q4b_lora2_proj_z_bf16<<<T * R, 256, 0, stream>>>(d_in, A, d_z_tmp, T, In, R);
        k_q4b_lora2_add_bz_bf16<<<(T * Out + 255) / 256, 256, 0, stream>>>(d_out, B, d_z_tmp, T, Out, R, hdr.scale);
    }

    void apply_site_f32(int layer, int site, const __nv_bfloat16* d_in, float* d_out, int T, cudaStream_t stream) const {
        if (!active || !d_payload || T <= 0 || T > Q4B_MAX_T) return;
        if (layer < 0 || layer >= 40 || site < 0 || site >= Q4B_MLORA2_SITES) return;
        if (((site_nonzero_mask[site] >> (unsigned)layer) & 1ULL) == 0ULL) return;
        const int R   = (int)hdr.rank;
        const int In  = q4b_site_in_dim(site);
        const int Out = q4b_site_out_dim(site);
        size_t off = site_elem_offset(layer, site);
        const __half* A = d_payload + off;
        const __half* B = A + q4b_site_a_elems(site, R);
        k_q4b_lora2_proj_z_bf16<<<T * R, 256, 0, stream>>>(d_in, A, d_z_tmp, T, In, R);
        k_q4b_lora2_add_bz_f32<<<(T * Out + 255) / 256, 256, 0, stream>>>(d_out, B, d_z_tmp, T, Out, R, hdr.scale);
    }
};

/* Pre-allocated Exact 40-Layer Trainer Buffers (<= 185 MiB scratch VRAM + <= 207 MiB AdamW VRAM + <= 402 MiB pinned RAM) */
struct Q4Exact40LState {
    bool   initialized;
    int    T_cap;
    size_t param_cap;
    uint32_t adam_step;
    uint32_t step_seed;
    int    accum_count;

    /* Compact Pinned Host Checkpoints (408.9 MiB total at T=512 -> strictly < 0.5 GiB extra RAM, 0 B swap!) */
    __nv_bfloat16* h_ckpt_hyper_in;     /* [40, T_cap, 8192] = 320.0 MiB at T=512 */
    __nv_bfloat16* h_ckpt_moe_out;      /* [40, T_cap, 2048] = 80.0 MiB at T=512 */
    __nv_bfloat16* h_ckpt_ple_hyper_in; /* [T_cap, 8192] = 8.0 MiB (pre-PLE Layer-1 snapshot) */
    int16_t*       h_ckpt_top8_e;       /* [40, T_cap, 8]    = 0.31 MiB */
    float*         h_ckpt_top8_w;       /* [40, T_cap, 8]    = 0.62 MiB */
    float*         h_dtop8_w_tmp;       /* [T_cap, 8]        = 16 KiB */
    float*         d_ple_sig_tmp;       /* [T_cap, 4]        = 8 KiB */

    /* Async T-N2 checkpoint copy stream */
    cudaStream_t   ckpt_stream;

    /* Packed sequence metadata on GPU */
    uint8_t*       d_seq_id;          /* [T_cap] */
    uint16_t*      d_local_pos;       /* [T_cap] */
    int*           d_act_pos;         /* [T_cap] */
    int*           d_act_tgt;         /* [T_cap] */
    float*         d_act_wt;          /* [T_cap] */

    /* Batched online-softmax lm_head scratch (24 MiB VRAM) */
    __nv_bfloat16* d_x_act;           /* [T_cap, 2048] = 2 MiB */
    float*         d_lm_z_chunk;      /* [T_cap, Q4B_LM_VCHUNK(8192)] = 16 MiB */
    __nv_bfloat16* d_lm_p_chunk;      /* [T_cap, Q4B_LM_VCHUNK(8192)] = 8 MiB */
    float*         d_lm_acc_w;        /* [T_cap, 2048] = 4 MiB */
    float*         d_lm_tgt_w;        /* [T_cap, 2048] = 4 MiB */
    float*         d_lm_mmax;         /* [T_cap] */
    float*         d_lm_lsum;         /* [T_cap] */
    float*         d_lm_ztgt;         /* [T_cap] */
    float*         d_lm_alpha;        /* [T_cap] */
    float*         d_loss_tok;        /* [T_cap] */

    /* Exact 40-layer backward gradient scratch (<= 110 MiB VRAM) */
    float*         d_grad_hyper;      /* [T_cap, 8192] = 16 MiB */
    float*         d_grad_x;          /* [T_cap, 2048] = 4 MiB */
    float*         d_grad_blk;        /* [T_cap, 2048] = 4 MiB */
    float*         d_grad_hnorm;      /* [T_cap, 8192] = 16 MiB */
    float*         d_grad_hc_up;      /* [T_cap, 8192] = 16 MiB */
    float*         d_grad_hc_lo;      /* [T_cap, 256]  = 0.5 MiB */
    float*         d_grad_hc_inj;     /* [T_cap, 4] */
    float*         d_grad_qkv;        /* [T_cap, 8192] = 16 MiB */
    float*         d_grad_z;          /* [T_cap, 4096] = 8 MiB */
    float*         d_grad_dn_out;     /* [T_cap, 4096] = 8 MiB */
    float*         d_grad_dn_norm;    /* [T_cap, 4096] = 8 MiB */
    float*         d_grad_dq_hv;      /* [T_cap, 4096] = 8 MiB */
    float*         d_grad_dk_hv;      /* [T_cap, 4096] = 8 MiB */
    float*         d_grad_a;          /* [T_cap, 32] */
    float*         d_grad_b;          /* [T_cap, 32] */
    float*         d_grad_k;          /* [T_cap, 512] */
    float*         d_grad_v;          /* [T_cap, 512] */
    float*         d_grad_sh_out;     /* [T_cap, 2048] = 4 MiB */
    float*         d_grad_sh_act;     /* [T_cap, 512] */
    float*         d_grad_sh_g;       /* [T_cap, 512] */
    float*         d_grad_sh_u;       /* [T_cap, 512] */
    float*         d_grad_sh_gate;    /* [T_cap] */
    float*         d_grad_router;     /* [T_cap, 256] */
    float*         d_grad_exp_out;    /* [T_cap, 2048] */
    float*         d_grad_exp_act;    /* [T_cap, 512] */
    float*         d_grad_exp_gu;     /* [T_cap, 1024] */
    float*         d_grad_exp_in;     /* [T_cap, 2048] */
    float*         d_dw_exp_tmp;      /* [T_cap] */
    int16_t*       d_top8_e_layer;    /* [T_cap, 8] */
    float*         d_dtop8_w_layer;   /* [T_cap, 8] */

    /* Recompute BF16 snapshots (<= 34 MiB VRAM) */
    __nv_bfloat16* d_rec_hyper_in;    /* [T_cap, 8192] = 8 MiB */
    __nv_bfloat16* d_rec_hyper_mid;   /* [T_cap, 8192] = 8 MiB */
    __nv_bfloat16* d_rec_hc_lo_pre;   /* [T_cap, 256] */
    __nv_bfloat16* d_rec_qkv_pre;     /* [T_cap, 8192] = 8 MiB */
    __nv_bfloat16* d_rec_q_prenorm;   /* [T_cap, 4096] = 4 MiB */
    __nv_bfloat16* d_rec_k_prenorm;   /* [T_cap, 512] */
    float*         d_rec_gqa_r;       /* [T_cap, 4096] = 8 MiB FP32 (exact Flash D = <dR, R>) */
    float*         d_rec_gqa_lse;     /* [T_cap, 16] */
    float*         d_rec_gqa_D;       /* [T_cap, 16] */
    __nv_bfloat16* d_rec_x_attn;      /* [T_cap, 2048] = 2 MiB */
    __nv_bfloat16* d_rec_x_mlp;       /* [T_cap, 2048] = 2 MiB */
    __nv_bfloat16* d_bf16_tmp;        /* [T_cap, 8192] = 8 MiB (FP32->BF16 GEMM adapter) */

    /* DeltaNet Exact Chunked Backward Scratch (48 MiB VRAM: 32 MiB S_ckpt + 16 MiB S_chunk_8h + 0.5 MiB dS_8h) */
    float*         d_dn_S_ckpt;       /* [Q4B_DN_MAX_CHUNKS, 32, 128, 128] = 32 MiB */
    float*         d_dn_S_chunk_8h;   /* [Q4B_DN_CHUNK, 8, 128, 128] = 16 MiB */
    float*         d_dn_dS_8h;        /* [8, 128, 128] = 0.5 MiB */

    /* LoRA v2 Training State (N4 Full-H32 FP32 Shadow + AdamW m/v + Grad Accum = 4 * 51.88 = 207.5 MiB at R=16) */
    float*         d_w_f32;
    float*         d_m_f32;
    float*         d_v_f32;
    float*         d_g_acc;
    float*         d_norm_partial;    /* [256] */
    float*         d_gnorm_scalar;    /* [1] */
    float*         d_lora_dy_b;       /* [T_cap * Q4B_MLORA2_MAX_RANK] */
    float*         d_lora_xa;         /* [T_cap * Q4B_MLORA2_MAX_RANK] */
    float*         d_lora_mat_f32;    /* [8192 * Q4B_MLORA2_MAX_RANK] temp A/B in FP32 for cuBLAS */

    void init_zero(void) { memset(this, 0, sizeof(*this)); }

    bool ensure_init(int req_T, size_t req_params, cudaStream_t stream) {
        if (req_T > Q4B_MAX_T) req_T = Q4B_MAX_T;
        if (!initialized || T_cap < req_T) {
            T_cap = Q4B_MAX_T;
            if (!ckpt_stream) cudaStreamCreateWithFlags(&ckpt_stream, cudaStreamNonBlocking);

            /* Pinned host checkpoints: 320 + 80 + 8 + 0.94 = 408.94 MiB < 0.5 GiB! */
            if (!h_ckpt_hyper_in) {
                if (cudaHostAlloc(&h_ckpt_hyper_in,     (size_t)40u * (size_t)T_cap * 8192u * 2u, cudaHostAllocDefault) != cudaSuccess) return false;
                if (cudaHostAlloc(&h_ckpt_moe_out,      (size_t)40u * (size_t)T_cap * 2048u * 2u, cudaHostAllocDefault) != cudaSuccess) return false;
                if (cudaHostAlloc(&h_ckpt_ple_hyper_in, (size_t)T_cap * 8192u * 2u, cudaHostAllocDefault) != cudaSuccess) return false;
                if (cudaHostAlloc(&h_ckpt_top8_e,       (size_t)40u * (size_t)T_cap * 8u * sizeof(int16_t), cudaHostAllocDefault) != cudaSuccess) return false;
                if (cudaHostAlloc(&h_ckpt_top8_w,       (size_t)40u * (size_t)T_cap * 8u * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
                if (cudaHostAlloc(&h_dtop8_w_tmp,       (size_t)T_cap * 8u * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
            }

            if (!d_seq_id) {
                if (cudaMalloc(&d_ple_sig_tmp,(size_t)T_cap * 4u * sizeof(float)) != cudaSuccess) return false;
                if (cudaMalloc(&d_seq_id,     (size_t)T_cap * sizeof(uint8_t)) != cudaSuccess) return false;
                if (cudaMalloc(&d_local_pos,  (size_t)T_cap * sizeof(uint16_t)) != cudaSuccess) return false;
                if (cudaMalloc(&d_act_pos,    (size_t)T_cap * sizeof(int)) != cudaSuccess) return false;
                if (cudaMalloc(&d_act_tgt,    (size_t)T_cap * sizeof(int)) != cudaSuccess) return false;
                if (cudaMalloc(&d_act_wt,     (size_t)T_cap * sizeof(float)) != cudaSuccess) return false;

                if (cudaMalloc(&d_x_act,      (size_t)T_cap * 2048u * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_lm_z_chunk, (size_t)T_cap * (size_t)Q4B_LM_VCHUNK * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_lm_p_chunk, (size_t)T_cap * (size_t)Q4B_LM_VCHUNK * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_lm_acc_w,   (size_t)T_cap * 2048u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_lm_tgt_w,   (size_t)T_cap * 2048u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_lm_mmax,    (size_t)T_cap * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_lm_lsum,    (size_t)T_cap * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_lm_ztgt,    (size_t)T_cap * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_lm_alpha,   (size_t)T_cap * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_loss_tok,   (size_t)T_cap * 4u) != cudaSuccess) return false;

                if (cudaMalloc(&d_grad_hyper,   (size_t)T_cap * 8192u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_x,       (size_t)T_cap * 2048u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_blk,     (size_t)T_cap * 2048u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_hnorm,   (size_t)T_cap * 8192u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_hc_up,   (size_t)T_cap * 8192u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_hc_lo,   (size_t)T_cap * 256u  * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_hc_inj,  (size_t)T_cap * 4u    * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_qkv,     (size_t)T_cap * 8192u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_z,       (size_t)T_cap * 4096u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_dn_out,  (size_t)T_cap * 4096u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_dn_norm, (size_t)T_cap * 4096u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_dq_hv,   (size_t)T_cap * 4096u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_dk_hv,   (size_t)T_cap * 4096u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_a,       (size_t)T_cap * 32u   * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_b,       (size_t)T_cap * 32u   * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_k,       (size_t)T_cap * 512u  * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_v,       (size_t)T_cap * 512u  * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_sh_out,  (size_t)T_cap * 2048u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_sh_act,  (size_t)T_cap * 512u  * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_sh_g,    (size_t)T_cap * 512u  * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_sh_u,    (size_t)T_cap * 512u  * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_sh_gate, (size_t)T_cap * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_router,  (size_t)T_cap * 256u  * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_exp_out, (size_t)T_cap * 2048u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_exp_act, (size_t)T_cap * 512u  * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_exp_gu,  (size_t)T_cap * 1024u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_grad_exp_in,  (size_t)T_cap * 2048u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_dw_exp_tmp,   (size_t)T_cap * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_top8_e_layer, (size_t)T_cap * 8u * sizeof(int16_t)) != cudaSuccess) return false;
                if (cudaMalloc(&d_dtop8_w_layer,(size_t)T_cap * 8u * sizeof(float)) != cudaSuccess) return false;

                if (cudaMalloc(&d_rec_hyper_in,  (size_t)T_cap * 8192u * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_hyper_mid, (size_t)T_cap * 8192u * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_hc_lo_pre, (size_t)T_cap * 256u  * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_qkv_pre,   (size_t)T_cap * 8192u * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_q_prenorm, (size_t)T_cap * 4096u * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_k_prenorm, (size_t)T_cap * 512u  * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_gqa_r,     (size_t)T_cap * 4096u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_gqa_lse,   (size_t)T_cap * 16u   * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_gqa_D,     (size_t)T_cap * 16u   * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_x_attn,    (size_t)T_cap * 2048u * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_rec_x_mlp,     (size_t)T_cap * 2048u * 2u) != cudaSuccess) return false;
                if (cudaMalloc(&d_bf16_tmp,      (size_t)T_cap * 8192u * 2u) != cudaSuccess) return false;

                if (cudaMalloc(&d_dn_S_ckpt,     (size_t)Q4B_DN_MAX_CHUNKS * 32u * 16384u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_dn_S_chunk_8h, (size_t)Q4B_DN_CHUNK * (size_t)Q4B_DN_HEAD_GROUP * 16384u * 4u) != cudaSuccess) return false;
                if (cudaMalloc(&d_dn_dS_8h,      (size_t)Q4B_DN_HEAD_GROUP * 16384u * 4u) != cudaSuccess) return false;

                if (cudaMalloc(&d_norm_partial,  256u * sizeof(float)) != cudaSuccess) return false;
                if (cudaMalloc(&d_gnorm_scalar,  sizeof(float)) != cudaSuccess) return false;
                if (cudaMalloc(&d_lora_dy_b,     (size_t)T_cap * (size_t)Q4B_MLORA2_MAX_RANK * sizeof(float)) != cudaSuccess) return false;
                if (cudaMalloc(&d_lora_xa,       (size_t)T_cap * (size_t)Q4B_MLORA2_MAX_RANK * sizeof(float)) != cudaSuccess) return false;
                if (cudaMalloc(&d_lora_mat_f32,  8192u * (size_t)Q4B_MLORA2_MAX_RANK * sizeof(float)) != cudaSuccess) return false;
            }
            step_seed = 0x50F74040u;
            initialized = true;
        }
        if (req_params > param_cap) {
            if (d_w_f32) cudaFree(d_w_f32);
            if (d_m_f32) cudaFree(d_m_f32);
            if (d_v_f32) cudaFree(d_v_f32);
            if (d_g_acc) cudaFree(d_g_acc);
            if (cudaMalloc(&d_w_f32, req_params * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_m_f32, req_params * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_v_f32, req_params * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&d_g_acc, req_params * sizeof(float)) != cudaSuccess) return false;
            unsigned int blk = (unsigned int)((req_params + 255u) / 256u);
            k_q4b_zero_f32<<<blk, 256, 0, stream>>>(d_m_f32, req_params);
            k_q4b_zero_f32<<<blk, 256, 0, stream>>>(d_v_f32, req_params);
            k_q4b_zero_f32<<<blk, 256, 0, stream>>>(d_g_acc, req_params);
            param_cap = req_params;
            adam_step = 0u;
            accum_count = 0;
        }
        return true;
    }

    void sync_shadow_from_f16(const __half* d_payload, size_t n_params, cudaStream_t stream) {
        unsigned int blk = (unsigned int)((n_params + 255u) / 256u);
        k_q4b_f16_to_f32_bulk<<<blk, 256, 0, stream>>>(d_payload, d_w_f32, n_params);
        k_q4b_zero_f32<<<blk, 256, 0, stream>>>(d_m_f32, n_params);
        k_q4b_zero_f32<<<blk, 256, 0, stream>>>(d_v_f32, n_params);
        k_q4b_zero_f32<<<blk, 256, 0, stream>>>(d_g_acc, n_params);
        adam_step = 0u;
        accum_count = 0;
    }
};

#endif /* COLONY_QWEN4_EXACT_BWD_40L_CUH */

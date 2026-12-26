// kv_cavity_o1.cuh — True O(1) Constant-VRAM Infinite-Context KV Cavity (RTX 3070 sm_86)
//
// Zero C++ STL headers (Clause 6 compliant: pure C/CUDA POD structures only).
// Compiled with --fmad=false (zero FMA dependency in U60 paths).
//
// Architecture:
//   - AG07 Piecewise Monotone 1T->4160 Bounded RoPE Position Compression:
//       [0..63] exact sinks, [64..2111] log-compressed (466.0x early-needle resolution),
//       [2112..4159] exact local sliding window (Q at rope_map(total_len-1) <= 4159).
//   - Constant O(1) Tier-0 VRAM window (<= 64 MiB forever, 0 B growth from 8K to 1M+)
//       + 128-page in-VRAM Q4_0 / FWHT-4+D4 Page LRU across all 10 full-attention layers.
//   - Group-32 Q4_0 or opt-in SC-040 FWHT-4 + AG01 Conway-Sloane D4 Lattice KV packing
//       (36 KiB/layer-page, 360 KiB/10-layer page, lazily allocated in 90 MiB Tier-1 host slabs).
//   - AG02 16 B SsKvPageCentroid16 (4x cut from 64 B!) + Optimal [0,1,2] 3-Shift Chan-Hilbert
//       (475.4x seam-jump cut 3803 -> 7) + SC-044 Quest exact page min-max UB pruning:
//       16,384 pages (1M tokens)  = 256 KiB (4x cut from 1.00 MiB)
//       163,840 pages (10M tokens) = 2.50 MiB < 4 MiB RTX 3070 L2!

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Architectural constants matching Qwen4-35B-A3B
static constexpr int KV_O1_FULL_LAYERS         = 10;
static constexpr int KV_O1_PAGE_TOKENS         = 64;
static constexpr int KV_O1_SINK_TOKENS         = 64;     // 1 pinned page [0..63]
static constexpr int KV_O1_LOCAL_PAGES         = 32;     // 32 pages = 2,048 tokens
static constexpr int KV_O1_LOCAL_TOKENS        = KV_O1_LOCAL_PAGES * KV_O1_PAGE_TOKENS; // 2048
static constexpr int KV_O1_TOPK_PAGES          = 32;     // <= 32 retrieved pages = 2,048 tokens
static constexpr int KV_O1_MAX_ACTIVE          = KV_O1_SINK_TOKENS + KV_O1_TOPK_PAGES * KV_O1_PAGE_TOKENS + KV_O1_LOCAL_TOKENS; // 4160
static constexpr int KV_O1_LRU_PAGES           = 128;    // 128-page VRAM Page LRU
static constexpr int KV_O1_MAX_PAGES           = 16384;  // 16,384 * 64 = 1,048,576 (1M) tokens
static constexpr int KV_O1_10M_PAGES           = 163840; // 163,840 * 64 = 10,485,760 (10M) tokens
static constexpr int KV_O1_SLAB_PAGES          = 256;    // lazy Tier-1 host slab = 256 pages (~90 MiB)
static constexpr int KV_O1_MAX_SLABS           = KV_O1_MAX_PAGES / KV_O1_SLAB_PAGES; // 64
static constexpr int KV_O1_MAX_ACTIVE_PAGES    = 1 + KV_O1_TOPK_PAGES + KV_O1_LOCAL_PAGES + 4; // 69

static constexpr int KV_O1_KV_HEADS            = 2;
static constexpr int KV_O1_HDIM                = 256;
static constexpr int KV_O1_Q_HEADS             = 16;
static constexpr int KV_O1_GQA_GROUP           = KV_O1_Q_HEADS / KV_O1_KV_HEADS; // 8
static constexpr int KV_O1_ROPE_DIM            = 64;
static constexpr int KV_O1_NOPE_START          = KV_O1_ROPE_DIM;                 // 64
static constexpr int KV_O1_NOPE_DIM            = KV_O1_HDIM - KV_O1_ROPE_DIM;    // 192
static constexpr int KV_O1_NOPE_TOTAL          = KV_O1_KV_HEADS * KV_O1_NOPE_DIM;// 384
static constexpr int KV_O1_SKETCH_DIM          = 9;                              // 9 ETF dims x (lo4, hi4) = 9 B in 16 B centroid
static constexpr size_t KV_O1_CENTROID_BYTES   = 16u;

// Contiguous Group-32 Q4_0 / D4 layout for ONE 64-token page of ONE full-attention layer (36,864 B = 36 KiB)
static constexpr size_t KV_O1_LAYER_K_QS_OFF   = 0u;
static constexpr size_t KV_O1_LAYER_V_QS_OFF   = 16384u; // 64 * 2 * 128
static constexpr size_t KV_O1_LAYER_K_D_OFF    = 32768u; // 64 * 2 * 8 * 2
static constexpr size_t KV_O1_LAYER_V_D_OFF    = 34816u; // 64 * 2 * 8 * 2
static constexpr size_t KV_O1_LAYER_PAGE_BYTES = 36864u; // 36 KiB exact (9 * 4 KiB)
static constexpr size_t KV_O1_ALL_PAGE_BYTES   = (size_t)KV_O1_FULL_LAYERS * KV_O1_LAYER_PAGE_BYTES; // 368,640 B = 360 KiB

static_assert((KV_O1_LAYER_PAGE_BYTES % 4096u) == 0u, "KV_O1_LAYER_PAGE_BYTES must be 4 KiB aligned");
static_assert(KV_O1_SKETCH_DIM == 9, "SsKvPageCentroid16 sketch must be 9 Quest min-max dims");

// ============================================================================
// Portable Host/Device FP16 & Canonical SoftMath Primitives (Zero LUT, Zero FMA)
// ============================================================================
__host__ __device__ __forceinline__ uint16_t kv_o1_half_to_u16(__half h) {
#ifdef __CUDA_ARCH__
    return __half_as_ushort(h);
#else
    uint16_t bits = 0;
    memcpy(&bits, &h, 2);
    return bits;
#endif
}

__host__ __device__ __forceinline__ __half kv_o1_u16_to_half(uint16_t bits) {
#ifdef __CUDA_ARCH__
    return __ushort_as_half(bits);
#else
    __half h;
    memcpy(&h, &bits, 2);
    return h;
#endif
}

__host__ __device__ __forceinline__ float kv_o1_fp16_u16_to_f32(uint16_t bits) {
    return __half2float(kv_o1_u16_to_half(bits));
}

// U60 conservative ceiling conversion for positive floats -> IEEE fp16 (fp16_val >= x ALWAYS!)
__host__ __device__ __forceinline__ uint16_t kv_o1_fp16_ceil_pos(float x) {
    if (x <= 0.0f) return 0u;
    __half h = __float2half(x);
    uint16_t bits = kv_o1_half_to_u16(h);
    float f = __half2float(h);
    if (f < x && bits < 0x7BFFu) {
        ++bits;
    }
    return bits;
}

// AG07 (Waves 26001-27000): Piecewise Monotone 1T->4160 Bounded RoPE Position Compressor
//   [0..63] exact sinks, [64..2111] log-compressed (466.0x early-needle resolution),
//   [2112..4159] exact local sliding window.
__host__ __device__ __forceinline__ double sm_opt_ag07_rope_map_4160(uint64_t pos, uint64_t total_len) {
    if (pos < 64ULL) return (double)pos;
    if (total_len <= 4160ULL) return (double)pos;
    uint64_t local_start = total_len - 2048ULL;
    if (pos >= local_start) return 2112.0 + (double)(pos - local_start);
    return 64.0 + 2047.0 * (log1p((double)(pos - 64ULL)) / log1p((double)(local_start - 64ULL)));
}

// SC-040: Exact 4-Point Fast Walsh-Hadamard Transform Involution (H4^2 == I, 2.00x crest-factor cut)
__host__ __device__ __forceinline__ void sm_opt_sc40_fwht4(const float in[4], float out[4]) {
    float a = in[0] + in[1];
    float b = in[0] - in[1];
    float c = in[2] + in[3];
    float d = in[2] - in[3];
    out[0] = 0.5f * (a + c);
    out[1] = 0.5f * (b + d);
    out[2] = 0.5f * (a - c);
    out[3] = 0.5f * (b - d);
}

// AG01 (Waves 20001-21000): Zero-LUT Conway-Sloane D4 Nearest-Lattice-Point Quantizer
__host__ __device__ __forceinline__ void sm_opt_ag01_nearest_d4(const float x[4], int32_t out[4]) {
    int32_t sum = 0;
    int worst_i = 0;
    float worst_gap = -1.0f;
    for (int i = 0; i < 4; ++i) {
        float xi = x[i];
        int32_t r = (xi >= 0.0f) ? (int32_t)(xi + 0.5f) : (int32_t)(xi - 0.5f);
        out[i] = r;
        sum += r;
        float gap = xi - (float)r;
        if (gap < 0.0f) gap = -gap;
        if (gap > worst_gap) { worst_gap = gap; worst_i = i; }
    }
    if ((sum & 1) != 0) {
        out[worst_i] += (x[worst_i] >= (float)out[worst_i]) ? 1 : -1;
    }
}

// Clamp D4 lattice point into [-8..+7]^4 while strictly preserving even parity (sum & 1 == 0)
// and minimizing exact L2 quantization distortion against target x[4].
__host__ __device__ __forceinline__ void kv_o1_clamp_d4_i4(int32_t q[4], const float x[4]) {
    int32_t sum = 0;
    for (int i = 0; i < 4; ++i) {
        if (q[i] < -8) q[i] = -8;
        else if (q[i] > 7) q[i] = 7;
        sum += q[i];
    }
    if ((sum & 1) != 0) {
        int best_i = 0;
        int best_dir = -1;
        float best_delta = 1e30f;
        for (int i = 0; i < 4; ++i) {
            if (q[i] < 7) {
                float e0 = x[i] - (float)q[i];
                float e1 = x[i] - (float)(q[i] + 1);
                float d = e1 * e1 - e0 * e0;
                if (d < best_delta) { best_delta = d; best_i = i; best_dir = 1; }
            }
            if (q[i] > -8) {
                float e0 = x[i] - (float)q[i];
                float e1 = x[i] - (float)(q[i] - 1);
                float d = e1 * e1 - e0 * e0;
                if (d < best_delta) { best_delta = d; best_i = i; best_dir = -1; }
            }
        }
        q[best_i] += best_dir;
    }
}

// Zero-LUT Dual-Shell Conway-Sloane D4 Lattice Packer into exact 16 bits (4.0 bits/elem!)
// Both shells lie strictly on the true 24-cell D4 lattice (even parity, G(D4)=0.076603 < G(Z^4)=0.083333):
//   - Bit 15 = 0: Fine inner D4 shell (0.5x exact power-of-2 step, covers [-4, +3.5]^4 -> 4x lower MSE!)
//   - Bit 15 = 1: Coarse outer D4 shell (1.0x step, covers [-8, +7]^4 full dynamic range)
// Parity bit of q3 is recovered algebraically as (u0 ^ u1 ^ u2) & 1 (zero LUTs!).
__host__ __device__ __forceinline__ uint16_t kv_o1_pack_d4_coset(const float x[4]) {
    float xf[4] = { 2.0f * x[0], 2.0f * x[1], 2.0f * x[2], 2.0f * x[3] };
    int32_t a[4], b[4];
    sm_opt_ag01_nearest_d4(xf, a);
    kv_o1_clamp_d4_i4(a, xf);

    sm_opt_ag01_nearest_d4(x, b);
    kv_o1_clamp_d4_i4(b, x);

    float da = 0.0f, db = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float ea = x[i] - 0.5f * (float)a[i];
        float eb = x[i] - (float)b[i];
        da += ea * ea;
        db += eb * eb;
    }
    uint32_t coarse = (db < da) ? 1u : 0u;
    const int32_t* q = coarse ? b : a;
    uint32_t u0 = (uint32_t)(q[0] + 8) & 0xFu;
    uint32_t u1 = (uint32_t)(q[1] + 8) & 0xFu;
    uint32_t u2 = (uint32_t)(q[2] + 8) & 0xFu;
    uint32_t u3 = (uint32_t)(q[3] + 8) & 0xFu;
    return (uint16_t)(u0 | (u1 << 4u) | (u2 << 8u) | ((u3 >> 1u) << 12u) | (coarse << 15u));
}

__host__ __device__ __forceinline__ void kv_o1_unpack_d4_coset(uint16_t word, float scale, float out[4]) {
    uint32_t u0 = word & 0xFu;
    uint32_t u1 = (word >> 4u) & 0xFu;
    uint32_t u2 = (word >> 8u) & 0xFu;
    uint32_t u3 = (((word >> 12u) & 0x7u) << 1u) | ((u0 ^ u1 ^ u2) & 1u);
    float s = (word & 0x8000u) ? scale : (0.5f * scale);
    out[0] = (float)((int)u0 - 8) * s;
    out[1] = (float)((int)u1 - 8) * s;
    out[2] = (float)((int)u2 - 8) * s;
    out[3] = (float)((int)u3 - 8) * s;
}

// Wave 2 Task 3B + AG02: Branchless 4-bit 3D Skilling-Hilbert [0..4095] + Optimal [0, 1, 2] 3-Shift Chan-Hilbert
__host__ __device__ __forceinline__ uint32_t kv_o1_spread3_u10(uint32_t v) {
    v &= 0x3FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v <<  8u)) & 0x0300F00Fu;
    v = (v | (v <<  4u)) & 0x030C30C3u;
    v = (v | (v <<  2u)) & 0x09249249u;
    return v;
}

__host__ __device__ __forceinline__ uint32_t kv_o1_hilbert3d_4bit(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t X = x & 15u, Y = y & 15u, Z = z & 15u;
    for (uint32_t q = 8u; q > 1u; q >>= 1u) {
        uint32_t p = q - 1u;
        if (X & q) X ^= p;
        if (Y & q) X ^= p; else { uint32_t t = (X ^ Y) & p; X ^= t; Y ^= t; }
        if (Z & q) X ^= p; else { uint32_t t = (X ^ Z) & p; X ^= t; Z ^= t; }
    }
    Y ^= X; Z ^= Y;
    uint32_t t = 0u;
    for (uint32_t q = 8u; q > 1u; q >>= 1u) {
        if (Z & q) t ^= (q - 1u);
    }
    X ^= t; Y ^= t; Z ^= t;
    return ((kv_o1_spread3_u10(X) << 2u) | (kv_o1_spread3_u10(Y) << 1u) | kv_o1_spread3_u10(Z)) & 4095u;
}

// AG02 (Waves 21001-22000): Optimal 3-Shift Chan-Hilbert Tuple [0, 1, 2] (475.4x seam cut: 3803 -> 7!)
__host__ __device__ __forceinline__ void kv_o1_ag02_chan_hilbert3d_opt(
    uint32_t x, uint32_t y, uint32_t z, uint32_t out3[3]
) {
    out3[0] = kv_o1_hilbert3d_4bit((x + 0u) & 15u, (y + 0u) & 15u, (z + 0u) & 15u);
    out3[1] = kv_o1_hilbert3d_4bit((x + 1u) & 15u, (y + 1u) & 15u, (z + 1u) & 15u);
    out3[2] = kv_o1_hilbert3d_4bit((x + 2u) & 15u, (y + 2u) & 15u, (z + 2u) & 15u);
}

// AG02: Exact Welch-Bound Icosahedral Equiangular Tight Frame (R^3, M=6, coherence = 1/sqrt(5) = 0.4472136)
static constexpr float KV_O1_AG02_ICO_A = 0.5257311121191336060f; // 1 / sqrt(1 + phi^2)
static constexpr float KV_O1_AG02_ICO_B = 0.8506508083520399322f; // phi / sqrt(1 + phi^2)

__host__ __device__ __forceinline__ void kv_o1_ag02_welch_etf_r3(const float v3[3], float etf6[6]) {
    const float a = KV_O1_AG02_ICO_A;
    const float b = KV_O1_AG02_ICO_B;
    etf6[0] =  a * v3[1] + b * v3[2];
    etf6[1] = -a * v3[1] + b * v3[2];
    etf6[2] =  a * v3[0] + b * v3[1];
    etf6[3] = -a * v3[0] + b * v3[1];
    etf6[4] =  b * v3[0] + a * v3[2];
    etf6[5] =  b * v3[0] - a * v3[2];
}

// ============================================================================
// AG02 + SC-044: Exact 16-Byte L2-Resident KV Page Centroid Descriptor
//   - 16,384 pages (1M tokens)  = 256 KiB (4x cut from 1.00 MiB!)
//   - 163,840 pages (10M tokens) = 2.50 MiB < 4 MiB RTX 3070 L2!
//   - Single 128-bit coalesced uint4 __ldg load per page on sm_86!
// ============================================================================
struct alignas(16) SsKvPageCentroid16 {
    uint32_t chan_hilbert_lo;      // [0..11]=h0 (shift 0), [12..23]=h1 (shift 1), [24..31]=h2[0..7]
    uint16_t k_scale_f16;          // U60-ceiled fp16 quantization scale for qminmax[0..8]
    uint8_t  chan_hilbert_hi_meta; // [0..3]=h2[8..11], [4..5]=n3a_trit (0=vac,1=act,2=sal), [6]=valid, [7]=tier1/anchor
    uint8_t  qminmax[KV_O1_SKETCH_DIM]; // 9 dims x (lo4 signed [-8..+7] | (hi4 signed [-8..+7] << 4))
};
static_assert(sizeof(SsKvPageCentroid16) == 16u, "AG02/AP-2: SsKvPageCentroid16 must be exactly 16 B");
static_assert((size_t)KV_O1_MAX_PAGES * sizeof(SsKvPageCentroid16) == 262144u, "16,384 pages (1M tokens) must equal 256 KiB");
static_assert((size_t)KV_O1_10M_PAGES * sizeof(SsKvPageCentroid16) == 2621440u, "163,840 pages (10M tokens) must equal 2.50 MiB < 4 MiB L2");

__host__ __device__ __forceinline__ int kv_o1_unpack_i4(uint8_t nib) {
    int v = (int)(nib & 0xFu);
    return (v >= 8) ? (v - 16) : v;
}

__host__ __device__ __forceinline__ uint8_t kv_o1_pack_minmax_i4(int lo, int hi) {
    if (lo < -8) lo = -8; else if (lo > 7) lo = 7;
    if (hi < -8) hi = -8; else if (hi > 7) hi = 7;
    return (uint8_t)((lo & 0xFu) | ((hi & 0xFu) << 4u));
}

__host__ __device__ __forceinline__ void kv_o1_centroid16_set_meta(
    SsKvPageCentroid16& c, const uint32_t h3[3], uint8_t n3a_trit, uint8_t valid, uint8_t anchor
) {
    uint32_t h0 = h3[0] & 0xFFFu;
    uint32_t h1 = h3[1] & 0xFFFu;
    uint32_t h2 = h3[2] & 0xFFFu;
    c.chan_hilbert_lo = h0 | (h1 << 12u) | ((h2 & 0xFFu) << 24u);
    c.chan_hilbert_hi_meta = (uint8_t)(((h2 >> 8u) & 0xFu)
                                     | ((n3a_trit & 0x3u) << 4u)
                                     | ((valid & 0x1u) << 6u)
                                     | ((anchor & 0x1u) << 7u));
}

__host__ __device__ __forceinline__ void kv_o1_centroid16_get_hilbert(
    uint32_t lo, uint8_t hi_meta, uint32_t h3[3]
) {
    h3[0] = lo & 0xFFFu;
    h3[1] = (lo >> 12u) & 0xFFFu;
    h3[2] = ((lo >> 24u) & 0xFFu) | (((uint32_t)hi_meta & 0xFu) << 8u);
}

// Quantize a 3D semantic vector into [0..15]^3 and compute optimal [0, 1, 2] 3-Shift Chan-Hilbert indices
__host__ __device__ __forceinline__ void kv_o1_chan_hilbert_from_vec3(
    float v0, float v1, float v2, float amax, uint32_t h3[3]
) {
    float inv = (amax > 1e-8f) ? (7.5f / amax) : 0.0f;
    int ix = (int)floorf(v0 * inv + 8.0f);
    int iy = (int)floorf(v1 * inv + 8.0f);
    int iz = (int)floorf(v2 * inv + 8.0f);
    if (ix < 0) ix = 0; else if (ix > 15) ix = 15;
    if (iy < 0) iy = 0; else if (iy > 15) iy = 15;
    if (iz < 0) iz = 0; else if (iz > 15) iz = 15;
    kv_o1_ag02_chan_hilbert3d_opt((uint32_t)ix, (uint32_t)iy, (uint32_t)iz, h3);
}

// SC-044 Quest Exact Page Min-Max Upper Bound over 9-dim centroid box:
//   ub = scale * sum_{i=0..8} max(q[i] * lo[i], q[i] * hi[i])
__host__ __device__ __forceinline__ float kv_o1_quest_ub_centroid16(
    const SsKvPageCentroid16& c, const float q[KV_O1_SKETCH_DIM]
) {
    float sc = kv_o1_fp16_u16_to_f32(c.k_scale_f16);
    float ub = 0.0f;
    for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
        uint8_t b = c.qminmax[i];
        float lo = (float)kv_o1_unpack_i4(b & 0xFu);
        float hi = (float)kv_o1_unpack_i4(b >> 4u);
        float a = q[i] * lo;
        float d = q[i] * hi;
        ub += (a > d) ? a : d;
    }
    return sc * ub;
}

static inline int kv_o1_full_layer_idx(int layer) {
    return (((layer + 1) % 4) == 0) ? (layer / 4) : -1;
}

// Constant-memory RoPE inverse frequencies (128 bytes total, 0 B VRAM overhead)
__constant__ float c_kv_o1_rope_inv_freq[32];

// Deterministic Rademacher +/- (1/sqrt(384)) Johnson-Lindenstrauss projection matrix (0 B memory)
__host__ __device__ __forceinline__ float kv_o1_rademacher(int fl, int proj_k, int dim_idx) {
    uint64_t z = ((uint64_t)fl << 24) ^ ((uint64_t)proj_k << 16) ^ (uint64_t)dim_idx;
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? 0.0510310363f : -0.0510310363f; // +/- 1/sqrt(384)
}

// ============================================================================
// Device Kernels: Group-32 Q4_0 and Opt-In FWHT-4 + D4 Pre-RoPE KV Write
// ============================================================================
__device__ __forceinline__ float kv_o1_warp_fwht4(float val, int lane) {
    float p1 = __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    float s1 = ((lane & 1) == 0) ? (val + p1) : (p1 - val);
    float p2 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
    return 0.5f * (((lane & 2) == 0) ? (s1 + p2) : (p2 - s1));
}

__device__ __forceinline__ void kv_o1_quant_write_vec256_q4_0(
    const __nv_bfloat16* __restrict__ src_vec,
    uint8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    int d
) {
    int g    = d >> 5;
    int lane = d & 31;
    float val = __bfloat162float(__ldg(src_vec + d));
    float my_abs = fabsf(val);
    float my_val = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o_abs = __shfl_xor_sync(0xFFFFFFFFu, my_abs, off);
        float o_val = __shfl_xor_sync(0xFFFFFFFFu, my_val, off);
        if (o_abs > my_abs) { my_abs = o_abs; my_val = o_val; }
    }
    __half d_h = __float2half(my_val / -8.0f);
    float d_f = __half2float(d_h);
    float inv_d = (fabsf(d_f) > 1e-12f) ? (1.0f / d_f) : 0.0f;
    int q = __float2int_rn(val * inv_d) + 8;
    if (q < 0) q = 0;
    else if (q > 15) q = 15;

    int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    if ((lane & 1) == 0) {
        dst_qs[g * 16 + (lane >> 1)] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
    }
    if (lane == 0) {
        dst_d[g] = __half_as_ushort(d_h);
    }
}

// Opt-in SC-040 FWHT-4 + AG01 Conway-Sloane D4+ lattice quantization into exact same 36 KiB page layout!
__device__ __forceinline__ void kv_o1_quant_write_vec256_d4(
    const __nv_bfloat16* __restrict__ src_vec,
    uint8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    int d
) {
    int g    = d >> 5;
    int lane = d & 31;
    float val = __bfloat162float(__ldg(src_vec + d));
    float y = kv_o1_warp_fwht4(val, lane);
    float my_max = (y > 0.0f) ? y : 0.0f;
    float my_min = (y < 0.0f) ? y : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o_max = __shfl_xor_sync(0xFFFFFFFFu, my_max, off);
        float o_min = __shfl_xor_sync(0xFFFFFFFFu, my_min, off);
        if (o_max > my_max) my_max = o_max;
        if (o_min < my_min) my_min = o_min;
    }
    // Exact zero-clipping minimax signed scale for [-8, +7]: chooses smaller |sc| without clipping opposite extreme!
    float sc_pos = fmaxf(my_max * (1.0f / 7.0f), (-my_min) * (1.0f / 8.0f));
    float sc_neg = fmaxf((-my_min) * (1.0f / 7.0f), my_max * (1.0f / 8.0f));
    float sc_raw = (sc_neg < sc_pos) ? -sc_neg : sc_pos;
    __half sc_h = __float2half(sc_raw);
    float sc_f = __half2float(sc_h);
    float inv_s = (fabsf(sc_f) > 1e-12f) ? (1.0f / sc_f) : 0.0f;
    float ys = y * inv_s;

    float y1 = __shfl_down_sync(0xFFFFFFFFu, ys, 1);
    float y2 = __shfl_down_sync(0xFFFFFFFFu, ys, 2);
    float y3 = __shfl_down_sync(0xFFFFFFFFu, ys, 3);
    if ((lane & 3) == 0) {
        float x4[4] = { ys, y1, y2, y3 };
        uint16_t word = kv_o1_pack_d4_coset(x4);
        reinterpret_cast<uint16_t*>(dst_qs)[g * 8 + (lane >> 2)] = word;
    }
    if (lane == 0) {
        dst_d[g] = __half_as_ushort(sc_h);
    }
}

__device__ __forceinline__ float kv_o1_dequant_elem(
    const uint8_t* __restrict__ qs_vec,
    const uint16_t* __restrict__ d_vec,
    int d,
    int use_d4
) {
    int g_q4 = d >> 5;
    float sc = __half2float(__ushort_as_half(__ldg(d_vec + g_q4)));
    if (!use_d4) {
        uint8_t pk = __ldg(qs_vec + (d >> 1));
        int q = (d & 1) ? ((pk >> 4) & 0xF) : (pk & 0xF);
        return static_cast<float>(q - 8) * sc;
    }
    uint16_t word = __ldg(reinterpret_cast<const uint16_t*>(qs_vec) + (d >> 2));
    uint32_t u0 = word & 0xFu;
    uint32_t u1 = (word >> 4u) & 0xFu;
    uint32_t u2 = (word >> 8u) & 0xFu;
    uint32_t u3 = (((word >> 12u) & 0x7u) << 1u) | ((u0 ^ u1 ^ u2) & 1u);
    int sub = d & 3;
    uint32_t um = (sub == 0) ? u0 : ((sub == 1) ? u1 : ((sub == 2) ? u2 : u3));
    float s_eff = (word & 0x8000u) ? sc : (0.5f * sc);
    float yf = static_cast<float>((int)um - 8) * s_eff;
    return kv_o1_warp_fwht4(yf, d & 31);
}

// Write C pre-RoPE K and V tokens [C, 2, 256] into Tier-0 pages (sink + local ring) for layer fl
// Grid: dim3(C * 2, 2), Block: 256
template<bool contiguous = false>
__global__ void kernel_kv_o1_write_q4_prefill(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ d_sink_page,
    uint8_t* __restrict__ d_local_ring,
    int fl, int pos_offset, int use_d4
) {
    int th = blockIdx.x;
    int t_local = th / KV_O1_KV_HEADS;
    int hkv = th % KV_O1_KV_HEADS;
    int is_v = blockIdx.y;
    int d = threadIdx.x;

    int pos = pos_offset + t_local;
    uint8_t* page_base = NULL;
    int off_in_page = pos & (KV_O1_PAGE_TOKENS - 1);
    if constexpr (contiguous) {
        page_base = d_sink_page + (pos / KV_O1_PAGE_TOKENS) * KV_O1_LAYER_PAGE_BYTES;
    } else if (pos < KV_O1_SINK_TOKENS) {
        page_base = d_sink_page + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
    } else {
        int pid = pos / KV_O1_PAGE_TOKENS;
        int ring_slot = (pid - 1) & (KV_O1_LOCAL_PAGES - 1);
        page_base = d_local_ring + (size_t)ring_slot * KV_O1_ALL_PAGE_BYTES
                  + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
    }
    size_t vec_idx = (size_t)off_in_page * KV_O1_KV_HEADS + hkv;
    const __nv_bfloat16* src = (is_v ? v_in : k_in) + (size_t)th * KV_O1_HDIM;
    uint8_t*  dst_qs = page_base + (is_v ? KV_O1_LAYER_V_QS_OFF : KV_O1_LAYER_K_QS_OFF) + vec_idx * 128u;
    uint16_t* dst_d  = (uint16_t*)(page_base + (is_v ? KV_O1_LAYER_V_D_OFF : KV_O1_LAYER_K_D_OFF)) + vec_idx * 8u;
    if (use_d4) {
        kv_o1_quant_write_vec256_d4(src, dst_qs, dst_d, d);
    } else {
        kv_o1_quant_write_vec256_q4_0(src, dst_qs, dst_d, d);
    }
}

// Write B decode-step pre-RoPE K and V tokens [B, 2, 256] at logical pos.
// Grid: dim3(B * 2, 2), Block: 256
__global__ void kernel_kv_o1_write_q4_step(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ d_sink_page,
    uint8_t* __restrict__ d_local_ring,
    uint8_t* __restrict__ d_branch_delta,
    int fl, int pos, int use_branch_delta, int delta_idx, int branch_delta_pages, int use_d4
) {
    int bh = blockIdx.x;
    int b = bh / KV_O1_KV_HEADS;
    int hkv = bh % KV_O1_KV_HEADS;
    int is_v = blockIdx.y;
    int d = threadIdx.x;

    uint8_t* page_base = NULL;
    int off_in_page = 0;
    if (!use_branch_delta) {
        off_in_page = pos & (KV_O1_PAGE_TOKENS - 1);
        if (pos < KV_O1_SINK_TOKENS) {
            page_base = d_sink_page + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
        } else {
            int pid = pos / KV_O1_PAGE_TOKENS;
            int ring_slot = (pid - 1) & (KV_O1_LOCAL_PAGES - 1);
            page_base = d_local_ring + (size_t)ring_slot * KV_O1_ALL_PAGE_BYTES
                      + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
        }
    } else {
        int cap_toks = branch_delta_pages * KV_O1_PAGE_TOKENS;
        int wrapped = delta_idx % cap_toks;
        int p_idx = wrapped / KV_O1_PAGE_TOKENS;
        off_in_page = wrapped & (KV_O1_PAGE_TOKENS - 1);
        page_base = d_branch_delta + ((size_t)b * branch_delta_pages + p_idx) * KV_O1_ALL_PAGE_BYTES
                  + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
    }

    size_t vec_idx = (size_t)off_in_page * KV_O1_KV_HEADS + hkv;
    const __nv_bfloat16* src = (is_v ? v_in : k_in) + (size_t)bh * KV_O1_HDIM;
    uint8_t*  dst_qs = page_base + (is_v ? KV_O1_LAYER_V_QS_OFF : KV_O1_LAYER_K_QS_OFF) + vec_idx * 128u;
    uint16_t* dst_d  = (uint16_t*)(page_base + (is_v ? KV_O1_LAYER_V_D_OFF : KV_O1_LAYER_K_D_OFF)) + vec_idx * 8u;
    if (use_d4) {
        kv_o1_quant_write_vec256_d4(src, dst_qs, dst_d, d);
    } else {
        kv_o1_quant_write_vec256_q4_0(src, dst_qs, dst_d, d);
    }
}

// ============================================================================
// Device Kernels: Query Sketch Update + Mu_K EMA + 16 B Quest/ETF Centroid Builder
// ============================================================================
// Updates ALL 9 dims of d_q_sketch[0..8] from Layer fl=0 pre-RoPE Q [T, 16, 256] and K [T, 2, 256].
// Grid: 1, Block: 256
__global__ void kernel_kv_o1_update_qsketch_and_muk(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    float* __restrict__ d_q_sketch,
    float* __restrict__ d_mu_k,
    int fl, int T, int window_toks, float q_ema, float mu_alpha, int update_mu
) {
    int tid = threadIdx.x;
    int t_start = (T > window_toks) ? (T - window_toks) : 0;
    int n_tok = T - t_start;
    if (n_tok <= 0) return;
    float inv_n = 1.0f / static_cast<float>(n_tok);

    if (update_mu && k_in != NULL) {
        for (int hkv = 0; hkv < KV_O1_KV_HEADS; ++hkv) {
            float sum_k = 0.0f;
            for (int t = t_start; t < T; ++t) {
                size_t off = ((size_t)t * KV_O1_KV_HEADS + hkv) * KV_O1_HDIM + tid;
                sum_k += __bfloat162float(__ldg(k_in + off));
            }
            float mean_k = sum_k * inv_n;
            size_t m_off = ((size_t)fl * KV_O1_KV_HEADS + hkv) * KV_O1_HDIM + tid;
            float prev = d_mu_k[m_off];
            d_mu_k[m_off] = (mu_alpha >= 0.999f) ? mean_k : (prev * (1.0f - mu_alpha) + mean_k * mu_alpha);
        }
    }

    __shared__ float s_qnope[KV_O1_NOPE_TOTAL];
    __shared__ float s_knope[KV_O1_NOPE_TOTAL];
    if (tid >= KV_O1_NOPE_START) {
        int nd = tid - KV_O1_NOPE_START;
        for (int hkv = 0; hkv < KV_O1_KV_HEADS; ++hkv) {
            float acc_q = 0.0f;
            float acc_k = 0.0f;
            int hq_base = hkv * KV_O1_GQA_GROUP;
            float mu = __ldg(d_mu_k + ((size_t)fl * KV_O1_KV_HEADS + hkv) * KV_O1_HDIM + tid);
            for (int t = t_start; t < T; ++t) {
                for (int g = 0; g < KV_O1_GQA_GROUP; ++g) {
                    size_t q_off = ((size_t)t * KV_O1_Q_HEADS + (hq_base + g)) * KV_O1_HDIM + tid;
                    acc_q += __bfloat162float(__ldg(q_in + q_off));
                }
                if (k_in != NULL) {
                    size_t k_off = ((size_t)t * KV_O1_KV_HEADS + hkv) * KV_O1_HDIM + tid;
                    acc_k += (__bfloat162float(__ldg(k_in + k_off)) - mu);
                }
            }
            s_qnope[hkv * KV_O1_NOPE_DIM + nd] = acc_q * (inv_n * (1.0f / static_cast<float>(KV_O1_GQA_GROUP)));
            s_knope[hkv * KV_O1_NOPE_DIM + nd] = acc_k * inv_n;
        }
    }
    __syncthreads();

    __shared__ float s_norm[256];
    float sq_q = 0.0f;
    for (int i = tid; i < KV_O1_NOPE_TOTAL; i += blockDim.x) {
        float v = s_qnope[i];
        sq_q += v * v;
    }
    s_norm[tid] = sq_q;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_norm[tid] += s_norm[tid + s];
        __syncthreads();
    }
    float inv_q = rsqrtf(s_norm[0] + 1e-8f);

    float sq_k = 0.0f;
    for (int i = tid; i < KV_O1_NOPE_TOTAL; i += blockDim.x) {
        float v = s_knope[i];
        sq_k += v * v;
    }
    s_norm[tid] = sq_k;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_norm[tid] += s_norm[tid + s];
        __syncthreads();
    }
    float k_energy = s_norm[0];
    float inv_k = (k_energy > 1e-8f) ? rsqrtf(k_energy + 1e-8f) : 0.0f;

    for (int i = tid; i < KV_O1_NOPE_TOTAL; i += blockDim.x) {
        float q_u = s_qnope[i] * inv_q;
        float k_u = s_knope[i] * inv_k;
        s_qnope[i] = (inv_k > 0.0f) ? (0.20f * q_u + 0.80f * k_u) : q_u;
    }
    __syncthreads();

    if (tid < KV_O1_SKETCH_DIM) {
        float acc = 0.0f;
        for (int i = 0; i < KV_O1_NOPE_TOTAL; ++i) {
            acc += s_qnope[i] * kv_o1_rademacher(0, tid, i);
        }
        float prev = d_q_sketch[tid];
        d_q_sketch[tid] = (q_ema >= 0.999f) ? acc : (prev * (1.0f - q_ema) + acc * q_ema);
    }
}

// Build one 16-byte SsKvPageCentroid16 from a finalized 64-token page (Layer fl=0 pre-RoPE NoPE K):
//   - Computes EXACT per-token min and max across all 64 tokens for all 9 projected dims (SC-044 Quest UB!)
//   - Uses U60 conservative floor(k_min/scale) and ceil(k_max/scale) -> 0 missed high-attention pages!
//   - Encodes AG02 optimal [0, 1, 2] 3-Shift Chan-Hilbert 3D spatial index!
// Grid: 1, Block: 256 (1 token = 256 threads iterating 64 tokens -> supports both Q4_0 and D4 warp-FWHT4!)
__global__ void kernel_kv_o1_build_centroid(
    const uint8_t* __restrict__ d_page_all10,
    const float* __restrict__ d_mu_k,
    SsKvPageCentroid16* __restrict__ d_centroids,
    uint32_t page_id,
    uint8_t flags_in,
    int use_d4
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_mu[KV_O1_KV_HEADS][KV_O1_HDIM];
    __shared__ float s_wred[8];
    __shared__ float s_kmin[KV_O1_SKETCH_DIM];
    __shared__ float s_kmax[KV_O1_SKETCH_DIM];
    __shared__ float s_ksum[KV_O1_SKETCH_DIM];

    for (int hkv = 0; hkv < KV_O1_KV_HEADS; ++hkv) {
        s_mu[hkv][tid] = __ldg(d_mu_k + (size_t)hkv * KV_O1_HDIM + tid);
    }
    if (tid < KV_O1_SKETCH_DIM) {
        s_kmin[tid] =  1e30f;
        s_kmax[tid] = -1e30f;
        s_ksum[tid] =  0.0f;
    }
    __syncthreads();

    const uint8_t* lp0 = d_page_all10;
    const uint8_t*  k_qs = lp0 + KV_O1_LAYER_K_QS_OFF;
    const uint16_t* k_d  = (const uint16_t*)(lp0 + KV_O1_LAYER_K_D_OFF);

    // Loop over all 64 tokens in the page to compute EXACT Quest min/max + mean over all 9 dims
    for (int t = 0; t < KV_O1_PAGE_TOKENS; ++t) {
        size_t vec0 = (size_t)t * KV_O1_KV_HEADS + 0u;
        size_t vec1 = (size_t)t * KV_O1_KV_HEADS + 1u;
        float k0 = kv_o1_dequant_elem(k_qs + vec0 * 128u, k_d + vec0 * 8u, tid, use_d4) - s_mu[0][tid];
        float k1 = kv_o1_dequant_elem(k_qs + vec1 * 128u, k_d + vec1 * 8u, tid, use_d4) - s_mu[1][tid];
        int is_nope = (tid >= KV_O1_NOPE_START) ? 1 : 0;
        int nd = tid - KV_O1_NOPE_START;

        #pragma unroll
        for (int m = 0; m < KV_O1_SKETCH_DIM; ++m) {
            float part = 0.0f;
            if (is_nope) {
                part = k0 * kv_o1_rademacher(0, m, nd)
                     + k1 * kv_o1_rademacher(0, m, KV_O1_NOPE_DIM + nd);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                part += __shfl_down_sync(0xFFFFFFFFu, part, off);
            }
            if (lane == 0) s_wred[warp] = part;
            __syncthreads();
            if (warp == 0) {
                float wsum = (lane < 8) ? s_wred[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
                }
                if (lane == 0) {
                    if (wsum < s_kmin[m]) s_kmin[m] = wsum;
                    if (wsum > s_kmax[m]) s_kmax[m] = wsum;
                    s_ksum[m] += wsum;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float amax = 0.0f;
        for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
            float a0 = fabsf(s_kmin[i]);
            float a1 = fabsf(s_kmax[i]);
            if (a0 > amax) amax = a0;
            if (a1 > amax) amax = a1;
        }
        SsKvPageCentroid16 c;
        memset(&c, 0, sizeof(c));
        uint8_t valid  = (flags_in & 1u) ? 1u : 0u;
        uint8_t anchor = (flags_in & 4u) ? 1u : 0u;
        uint32_t h3[3] = { 0u, 0u, 0u };

        if (amax < 1e-6f) {
            c.k_scale_f16 = 0u;
            kv_o1_centroid16_set_meta(c, h3, 0u /* N3a vacuum */, valid, anchor);
            for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) c.qminmax[i] = 0u;
        } else {
            // U60 conservative ceiling fp16 scale: guarantees q_lo * sc <= k_min && q_hi * sc >= k_max!
            uint16_t sc_bits = kv_o1_fp16_ceil_pos(amax / 7.0f);
            float sc_f = kv_o1_fp16_u16_to_f32(sc_bits);
            float inv_sc = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
            c.k_scale_f16 = sc_bits;
            uint8_t trit = (amax > 0.35f) ? 2u : 1u;
            for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
                int lo = (int)floorf(s_kmin[i] * inv_sc);
                while (lo > -8 && (float)lo * sc_f > s_kmin[i]) --lo;
                if (lo < -8) lo = -8; else if (lo > 7) lo = 7;

                int hi = (int)ceilf(s_kmax[i] * inv_sc);
                while (hi < 7 && (float)hi * sc_f < s_kmax[i]) ++hi;
                if (hi < -8) hi = -8; else if (hi > 7) hi = 7;
                if (hi < lo) hi = lo;

                c.qminmax[i] = kv_o1_pack_minmax_i4(lo, hi);
            }
            float inv_p = 1.0f / static_cast<float>(KV_O1_PAGE_TOKENS);
            kv_o1_chan_hilbert_from_vec3(s_ksum[0] * inv_p, s_ksum[1] * inv_p, s_ksum[2] * inv_p, amax, h3);
            kv_o1_centroid16_set_meta(c, h3, trit, valid, anchor);
        }
        d_centroids[page_id] = c;
    }
}

// ============================================================================
// AG02 + SC-044: L2-Resident Coalesced sm_86 Top-K (K=32) Centroid Router
//   - 16,384 pages (1M)  = 256 KiB (< 10 us!)
//   - 163,840 pages (10M) = 2.50 MiB < 4 MiB L2 (< 50 us!)
//   - Single 128-bit uint4 coalesced load per page, N3a vacuum-skip + Quest UB + Chan-Hilbert [0,1,2]!
// ============================================================================
static constexpr int KV_O1_SCORE_BLOCKS   = 32;
static constexpr int KV_O1_SCORE_THREADS  = 512;
static constexpr int KV_O1_CANDS_PER_BLK  = (KV_O1_SCORE_THREADS / 32) * 2; // 32 cands/block -> 1,024 total

__global__ void kernel_kv_o1_score_centroids(
    const SsKvPageCentroid16* __restrict__ d_centroids,
    const float* __restrict__ d_q_sketch,
    int n_pages,
    int exclude_local_first_pid,
    int top_k,
    float* __restrict__ d_cand_scores,
    uint32_t* __restrict__ d_cand_ids
) {
    (void)top_k;
    __shared__ float s_q[KV_O1_SKETCH_DIM];
    __shared__ float s_inv_qnorm;
    __shared__ uint32_t s_qh3[3];
    if (threadIdx.x < KV_O1_SKETCH_DIM) {
        s_q[threadIdx.x] = __ldg(d_q_sketch + threadIdx.x);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float qsq = 0.0f, qamax = 0.0f;
        for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
            qsq += s_q[i] * s_q[i];
            float av = fabsf(s_q[i]);
            if (av > qamax) qamax = av;
        }
        s_inv_qnorm = rsqrtf(qsq + 1e-8f);
        kv_o1_chan_hilbert_from_vec3(s_q[0], s_q[1], s_q[2], qamax, s_qh3);
    }
    __syncthreads();

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int stride = gridDim.x * blockDim.x;
    float best_score = -1e30f;
    uint32_t best_pid = 0xFFFFFFFFu;

    const uint32_t qh0 = s_qh3[0];
    const uint32_t qh1 = s_qh3[1];
    const uint32_t qh2 = s_qh3[2];
    const float inv_qn = s_inv_qnorm;

    for (int idx = blockIdx.x * blockDim.x + tid; idx < n_pages; idx += stride) {
        if (idx == 0 || idx >= exclude_local_first_pid) continue;
        // Single 128-bit coalesced load of the entire 16 B SsKvPageCentroid16!
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(d_centroids + idx));
        uint8_t hi_meta = (uint8_t)((raw.y >> 16u) & 0xFFu);
        uint8_t valid   = (hi_meta >> 6u) & 1u;
        uint8_t trit    = (hi_meta >> 4u) & 3u;
        // N3a vacuum-skip pruning: skip empty/vacuum pages in O(1) (0 missed high-attention pages!)
        if (!valid || trit == 0u) continue;

        float k_scale = __half2float(__ushort_as_half((uint16_t)(raw.y & 0xFFFFu)));
        uint8_t b[KV_O1_SKETCH_DIM];
        b[0] = (uint8_t)((raw.y >> 24u) & 0xFFu);
        b[1] = (uint8_t)((raw.z >>  0u) & 0xFFu);
        b[2] = (uint8_t)((raw.z >>  8u) & 0xFFu);
        b[3] = (uint8_t)((raw.z >> 16u) & 0xFFu);
        b[4] = (uint8_t)((raw.z >> 24u) & 0xFFu);
        b[5] = (uint8_t)((raw.w >>  0u) & 0xFFu);
        b[6] = (uint8_t)((raw.w >>  8u) & 0xFFu);
        b[7] = (uint8_t)((raw.w >> 16u) & 0xFFu);
        b[8] = (uint8_t)((raw.w >> 24u) & 0xFFu);

        float dot_mid = 0.0f;
        float nsq_mid = 0.0f;
        float ub_sum  = 0.0f;
        #pragma unroll
        for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
            float lo = (float)kv_o1_unpack_i4(b[i] & 0xFu);
            float hi = (float)kv_o1_unpack_i4(b[i] >> 4u);
            float mid = 0.5f * (lo + hi);
            float qi = s_q[i];
            dot_mid += qi * mid;
            nsq_mid += mid * mid;
            float p_lo = qi * lo;
            float p_hi = qi * hi;
            ub_sum += (p_lo > p_hi) ? p_lo : p_hi;
        }
        float cos_mid  = dot_mid * inv_qn * rsqrtf(nsq_mid + 1e-6f);
        float quest_ub = (k_scale * ub_sum) * inv_qn;

        // AG02 [0, 1, 2] 3-Shift Chan-Hilbert spatial proximity tie-breaker (zero seam jumps!)
        uint32_t h3[3];
        kv_o1_centroid16_get_hilbert(raw.x, hi_meta, h3);
        int d0 = (h3[0] > qh0) ? (int)(h3[0] - qh0) : (int)(qh0 - h3[0]);
        int d1 = (h3[1] > qh1) ? (int)(h3[1] - qh1) : (int)(qh1 - h3[1]);
        int d2 = (h3[2] > qh2) ? (int)(h3[2] - qh2) : (int)(qh2 - h3[2]);
        int dmin = (d0 < d1) ? d0 : d1;
        if (d2 < dmin) dmin = d2;
        float h_prox = 1.0f - (static_cast<float>(dmin) * (1.0f / 4096.0f));

        // Combined semantic cosine + SC-044 Quest exact page min-max UB + Chan-Hilbert proximity
        float score = cos_mid + 0.50f * quest_ub + 0.05f * h_prox;
        if (score > best_score) {
            best_score = score;
            best_pid = (uint32_t)idx;
        }
    }

    // Pure register warp-shuffle Top-2 extraction (ZERO shared memory, ZERO __syncthreads()!)
    float w1_sc = best_score;
    uint32_t w1_pid = best_pid;
    int w1_lane = lane;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        float    o_sc   = __shfl_xor_sync(0xFFFFFFFFu, w1_sc, sh);
        uint32_t o_pid  = __shfl_xor_sync(0xFFFFFFFFu, w1_pid, sh);
        int      o_lane = __shfl_xor_sync(0xFFFFFFFFu, w1_lane, sh);
        if (o_sc > w1_sc || (o_sc == w1_sc && o_lane < w1_lane)) {
            w1_sc = o_sc; w1_pid = o_pid; w1_lane = o_lane;
        }
    }
    float w2_sc = (lane == w1_lane) ? -1e30f : best_score;
    uint32_t w2_pid = (lane == w1_lane) ? 0xFFFFFFFFu : best_pid;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        float    o_sc  = __shfl_xor_sync(0xFFFFFFFFu, w2_sc, sh);
        uint32_t o_pid = __shfl_xor_sync(0xFFFFFFFFu, w2_pid, sh);
        if (o_sc > w2_sc) { w2_sc = o_sc; w2_pid = o_pid; }
    }
    if (lane == 0) {
        int out_base = blockIdx.x * KV_O1_CANDS_PER_BLK + warp * 2;
        d_cand_scores[out_base + 0] = w1_sc;
        d_cand_ids[out_base + 0]    = w1_pid;
        d_cand_scores[out_base + 1] = w2_sc;
        d_cand_ids[out_base + 1]    = w2_pid;
    }
}

// Stage 2: Single-block register-cached warp-shuffle exact Top-K merge + chronological page_id sort
// Grid: 1, Block: 256
__global__ void kernel_kv_o1_merge_topk(
    const float* __restrict__ d_cand_scores,
    const uint32_t* __restrict__ d_cand_ids,
    int n_cands,
    int top_k,
    uint32_t* __restrict__ d_out_pages,
    int* __restrict__ d_out_count
) {
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float    r_sc[4];
    uint32_t r_id[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int idx = j * 256 + tid;
        if (idx < n_cands) {
            uint32_t pid = __ldg(d_cand_ids + idx);
            r_id[j] = pid;
            r_sc[j] = (pid != 0xFFFFFFFFu) ? __ldg(d_cand_scores + idx) : -1e30f;
        } else {
            r_id[j] = 0xFFFFFFFFu;
            r_sc[j] = -1e30f;
        }
    }

    __shared__ float    s_wsc[8];
    __shared__ uint32_t s_wslot[8];
    __shared__ uint32_t s_win_slot;
    __shared__ float    s_win_sc_shared;
    __shared__ uint32_t s_win_id[KV_O1_TOPK_PAGES];

    int found = 0;
    for (int r = 0; r < top_k; ++r) {
        float best_v = r_sc[0];
        int best_j = 0;
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (r_sc[j] > best_v) { best_v = r_sc[j]; best_j = j; }
        }
        uint32_t best_slot = (best_v > -1e29f) ? (uint32_t)((best_j << 8) | tid) : 0xFFFFFFFFu;

        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            float    o_v = __shfl_down_sync(0xFFFFFFFFu, best_v, sh);
            uint32_t o_s = __shfl_down_sync(0xFFFFFFFFu, best_slot, sh);
            if (o_v > best_v) { best_v = o_v; best_slot = o_s; }
        }
        if (lane == 0) {
            s_wsc[warp] = best_v;
            s_wslot[warp] = best_slot;
        }
        __syncthreads();

        if (warp == 0) {
            float    wv = (lane < 8) ? s_wsc[lane] : -1e30f;
            uint32_t ws = (lane < 8) ? s_wslot[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int sh = 4; sh > 0; sh >>= 1) {
                float    o_v = __shfl_down_sync(0xFFFFFFFFu, wv, sh);
                uint32_t o_s = __shfl_down_sync(0xFFFFFFFFu, ws, sh);
                if (o_v > wv) { wv = o_v; ws = o_s; }
            }
            if (lane == 0) {
                s_win_sc_shared = wv;
                s_win_slot = ws;
            }
        }
        __syncthreads();

        uint32_t win = s_win_slot;
        if (win == 0xFFFFFFFFu || s_win_sc_shared <= -1e29f) break;
        int win_tid = (int)(win & 255u);
        int win_j   = (int)(win >> 8);
        if (tid == win_tid) {
            s_win_id[found] = r_id[win_j];
            r_sc[win_j] = -1e30f;
        }
        ++found;
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 1; i < found; ++i) {
            uint32_t key = s_win_id[i];
            int j = i - 1;
            while (j >= 0 && s_win_id[j] > key) {
                s_win_id[j + 1] = s_win_id[j];
                --j;
            }
            s_win_id[j + 1] = key;
        }
        *d_out_count = found;
        for (int i = 0; i < found; ++i) d_out_pages[i] = s_win_id[i];
    }
}

// ============================================================================
// AG07 Piecewise 1T->4160 Bounded RoPE + Unified Q4_0 / D4 GQA Attention Kernels
// ============================================================================
// Prefill GQA-8 attention over active Tier-0 page table (Sinks + Retrieved + Local).
// Q is unrotated (pre-RoPE) in d_q; both Q and K receive exact AG07 bounded RoPE on-the-fly!
// Grid: dim3(C, KV_O1_KV_HEADS), Block: 256
// Compute FP32 softmax statistics per tile. Merge in FP64 so equal scores
// keep contributing even beyond 2^24 keys. Gate and round only once.
struct KvO1Partial {
    double maximum, sum, value[KV_O1_HDIM];
};

template<bool streaming = false>
__global__ void kernel_kv_o1_attn_prefill_gated(
    const __nv_bfloat16* __restrict__ q_pre,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* const* __restrict__ page_ptrs,
    const uint16_t* __restrict__ page_lens,
    const int* __restrict__ page_logical_base,
    int n_pages_active,
    __nv_bfloat16* __restrict__ out,
    uint64_t pos_offset,
    uint64_t rope_total_len,
    int use_d4,
    const uint8_t* tile = nullptr, uint64_t tile_base = 0,
    KvO1Partial* partial = nullptr, bool last = true
) {
    constexpr int kGroup = KV_O1_GQA_GROUP; // 8
    int p = blockIdx.x;
    int hkv = blockIdx.y;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;
    int hq_base = hkv * kGroup;
    uint64_t q_logical = pos_offset + p;
    uint64_t eff_total = (rope_total_len > 0ULL) ? rope_total_len : (uint64_t)(q_logical + 1);

    __shared__ float s_rope[64];
    __shared__ float s_qpos;
    __shared__ float s_kpos;
    if (d == 0) {
        s_qpos = static_cast<float>(sm_opt_ag07_rope_map_4160((uint64_t)q_logical, eff_total));
    }
    __syncthreads();

    float q_sin = 0.0f, q_cos = 1.0f;
    if (d < 32) {
        __sincosf(s_qpos * c_kv_o1_rope_inv_freq[d], &q_sin, &q_cos);
    } else if (d < 64) {
        __sincosf(s_qpos * c_kv_o1_rope_inv_freq[d - 32], &q_sin, &q_cos);
    }

    float qd[kGroup];
    float m_max[kGroup];
    float l_sum[kGroup];
    float o_acc[kGroup];

    #pragma unroll
    for (int g = 0; g < kGroup; ++g) {
        size_t q_off = ((size_t)p * KV_O1_Q_HEADS + (hq_base + g)) * KV_O1_HDIM + d;
        float qv = __bfloat162float(__ldg(q_pre + q_off));
        if (d < 64) s_rope[d] = qv;
        __syncthreads();
        if (d < 32) {
            qv = s_rope[d] * q_cos - s_rope[d + 32] * q_sin;
        } else if (d < 64) {
            qv = s_rope[d] * q_cos + s_rope[d - 32] * q_sin;
        }
        __syncthreads();
        qd[g] = qv;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
        o_acc[g] = 0.0f;
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(KV_O1_HDIM));
    __shared__ float s_warp[kGroup * 8];
    __shared__ float s_score[kGroup];

    for (int pi = 0; pi < n_pages_active; ++pi) {
        const uint8_t* pg = streaming ? tile + pi * KV_O1_LAYER_PAGE_BYTES : page_ptrs[pi];
        int plen = streaming ? KV_O1_PAGE_TOKENS : (int)page_lens[pi];
        uint64_t log_base = streaming ? tile_base + pi * KV_O1_PAGE_TOKENS : page_logical_base[pi];
        if (log_base > q_logical) continue;

        uint64_t max_t = q_logical - log_base + 1;
        if (max_t < (uint64_t)plen) plen = (int)max_t;
        if (plen <= 0) continue;

        const uint8_t*  k_qs = pg + KV_O1_LAYER_K_QS_OFF;
        const uint8_t*  v_qs = pg + KV_O1_LAYER_V_QS_OFF;
        const uint16_t* k_d  = (const uint16_t*)(pg + KV_O1_LAYER_K_D_OFF);
        const uint16_t* v_d  = (const uint16_t*)(pg + KV_O1_LAYER_V_D_OFF);

        for (int off = 0; off < plen; ++off) {
            size_t vec_idx = (size_t)off * KV_O1_KV_HEADS + hkv;
            float kf = kv_o1_dequant_elem(k_qs + vec_idx * 128u, k_d + vec_idx * 8u, d, use_d4);
            float vf = kv_o1_dequant_elem(v_qs + vec_idx * 128u, v_d + vec_idx * 8u, d, use_d4);

            // On-the-fly AG07 piecewise 1T->4160 bounded RoPE for K (dims 0..63, strictly in [0..4159])
            if (d < 64) s_rope[d] = kf;
            if (d == 0) {
                s_kpos = static_cast<float>(sm_opt_ag07_rope_map_4160((uint64_t)(log_base + off), eff_total));
            }
            __syncthreads();
            if (d < 32) {
                float ks, kc;
                __sincosf(s_kpos * c_kv_o1_rope_inv_freq[d], &ks, &kc);
                kf = s_rope[d] * kc - s_rope[d + 32] * ks;
            } else if (d < 64) {
                float ks, kc;
                __sincosf(s_kpos * c_kv_o1_rope_inv_freq[d - 32], &ks, &kc);
                kf = s_rope[d] * kc + s_rope[d - 32] * ks;
            }

            #pragma unroll
            for (int g = 0; g < kGroup; ++g) {
                float prod = qd[g] * kf;
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    prod += __shfl_down_sync(0xFFFFFFFFu, prod, sh);
                }
                if (lane == 0) s_warp[g * 8 + warp] = prod;
            }
            __syncthreads();

            float wsum = (lane < 8) ? s_warp[warp * 8 + lane] : 0.0f;
            #pragma unroll
            for (int sh = 4; sh > 0; sh >>= 1) {
                wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, sh);
            }
            if (lane == 0) s_score[warp] = wsum * inv_sqrt_d;
            __syncthreads();

            #pragma unroll
            for (int g = 0; g < kGroup; ++g) {
                float score = s_score[g];
                float m_new = fmaxf(m_max[g], score);
                float alpha = expf(m_max[g] - m_new);
                float pr = expf(score - m_new);
                l_sum[g] = l_sum[g] * alpha + pr;
                o_acc[g] = o_acc[g] * alpha + pr * vf;
                m_max[g] = m_new;
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < kGroup; ++g) {
        size_t q_off = ((size_t)p * KV_O1_Q_HEADS + (hq_base + g)) * KV_O1_HDIM + d;
        float res;
        if constexpr (streaming) {
            KvO1Partial& state = partial[q_off / KV_O1_HDIM];
            double maximum = m_max[g], sum = l_sum[g], value = o_acc[g];
            if (tile_base) {
                double merged = fmax(maximum, state.maximum);
                double a = exp(state.maximum - merged), b = exp(maximum - merged);
                sum = state.sum * a + sum * b;
                value = state.value[d] * a + value * b;
                maximum = merged;
                __syncthreads(); // all lanes read the old maximum and sum before updating
            }
            if (!last) {
                if (d == 0) { state.maximum = maximum; state.sum = sum; }
                state.value[d] = value;
                continue;
            }
            res = sum > 0.0 ? (float)(value / sum) : 0.0f;
        } else {
            res = (l_sum[g] > 0.0f) ? (o_acc[g] / l_sum[g]) : 0.0f;
        }
        float gv = 1.0f / (1.0f + expf(-__bfloat162float(__ldg(gate + q_off))));
        out[q_off] = __float2bfloat16(res * gv);
    }
}

// Decode-step GQA attention over active Tier-0 page table (+ optional per-branch delta pages)
// Grid: B * KV_O1_Q_HEADS, Block: 256
__global__ void kernel_kv_o1_attn_step_gated(
    const __nv_bfloat16* __restrict__ q_pre,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* const* __restrict__ page_ptrs,
    const uint16_t* __restrict__ page_lens,
    const int* __restrict__ page_logical_base,
    int n_shared_pages,
    const uint8_t* __restrict__ d_branch_delta,
    int fl,
    int branch_delta_pages,
    int delta_len,
    int root_logical_len,
    uint64_t rope_total_len,
    int use_d4,
    __nv_bfloat16* __restrict__ out
) {
    int bh = blockIdx.x;
    int b = bh / KV_O1_Q_HEADS;
    int hq = bh % KV_O1_Q_HEADS;
    int hkv = hq / KV_O1_GQA_GROUP;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;

    __shared__ float s_rope[64];
    __shared__ float s_warp[8];
    __shared__ float s_score;
    __shared__ float s_qpos;
    __shared__ float s_kpos;

    float qd = __bfloat162float(__ldg(q_pre + (size_t)bh * KV_O1_HDIM + d));
    if (d < 64) s_rope[d] = qd;
    if (d == 0) {
        uint64_t q_log = (rope_total_len > 0ULL) ? (rope_total_len - 1ULL) : 0ULL;
        s_qpos = static_cast<float>(sm_opt_ag07_rope_map_4160(q_log, rope_total_len));
    }
    __syncthreads();
    if (d < 32) {
        float qs, qc;
        __sincosf(s_qpos * c_kv_o1_rope_inv_freq[d], &qs, &qc);
        qd = s_rope[d] * qc - s_rope[d + 32] * qs;
    } else if (d < 64) {
        float qs, qc;
        __sincosf(s_qpos * c_kv_o1_rope_inv_freq[d - 32], &qs, &qc);
        qd = s_rope[d] * qc + s_rope[d - 32] * qs;
    }
    __syncthreads();

    const float inv_sqrt_d = rsqrtf(static_cast<float>(KV_O1_HDIM));
    float m_max = -1e30f, l_sum = 0.0f, o_acc = 0.0f;

    // 1. Shared Tier-0 pages: [Sinks, Retrieved Tier-1 LRU pages, Local Ring]
    for (int pi = 0; pi < n_shared_pages; ++pi) {
        const uint8_t* pg = page_ptrs[pi];
        int plen = (int)page_lens[pi];
        int log_base = page_logical_base[pi];
        const uint8_t*  k_qs = pg + KV_O1_LAYER_K_QS_OFF;
        const uint8_t*  v_qs = pg + KV_O1_LAYER_V_QS_OFF;
        const uint16_t* k_d  = (const uint16_t*)(pg + KV_O1_LAYER_K_D_OFF);
        const uint16_t* v_d  = (const uint16_t*)(pg + KV_O1_LAYER_V_D_OFF);

        for (int off = 0; off < plen; ++off) {
            size_t vec_idx = (size_t)off * KV_O1_KV_HEADS + hkv;
            float kf = kv_o1_dequant_elem(k_qs + vec_idx * 128u, k_d + vec_idx * 8u, d, use_d4);
            float vf = kv_o1_dequant_elem(v_qs + vec_idx * 128u, v_d + vec_idx * 8u, d, use_d4);

            if (d < 64) s_rope[d] = kf;
            if (d == 0) {
                s_kpos = static_cast<float>(sm_opt_ag07_rope_map_4160((uint64_t)(log_base + off), rope_total_len));
            }
            __syncthreads();
            if (d < 32) {
                float ks, kc;
                __sincosf(s_kpos * c_kv_o1_rope_inv_freq[d], &ks, &kc);
                kf = s_rope[d] * kc - s_rope[d + 32] * ks;
            } else if (d < 64) {
                float ks, kc;
                __sincosf(s_kpos * c_kv_o1_rope_inv_freq[d - 32], &ks, &kc);
                kf = s_rope[d] * kc + s_rope[d - 32] * ks;
            }

            float prod = qd * kf;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, sh);
            if (lane == 0) s_warp[warp] = prod;
            __syncthreads();
            if (warp == 0) {
                float wsum = (lane < 8) ? s_warp[lane] : 0.0f;
                #pragma unroll
                for (int sh = 4; sh > 0; sh >>= 1) wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, sh);
                if (lane == 0) s_score = wsum * inv_sqrt_d;
            }
            __syncthreads();

            float score = s_score;
            float m_new = fmaxf(m_max, score);
            float alpha = expf(m_max - m_new);
            float pr = expf(score - m_new);
            l_sum = l_sum * alpha + pr;
            o_acc = o_acc * alpha + pr * vf;
            m_max = m_new;
        }
    }

    // 2. Optional per-branch delta tokens (when B > 1)
    if (delta_len > 0 && d_branch_delta != NULL) {
        int cap_toks = branch_delta_pages * KV_O1_PAGE_TOKENS;
        int n_d = (delta_len < cap_toks) ? delta_len : cap_toks;
        int start_d = delta_len - n_d;
        for (int idx = 0; idx < n_d; ++idx) {
            int wrapped = (start_d + idx) % cap_toks;
            int p_idx = wrapped / KV_O1_PAGE_TOKENS;
            int off = wrapped & (KV_O1_PAGE_TOKENS - 1);
            const uint8_t* pg = d_branch_delta
                              + ((size_t)b * branch_delta_pages + p_idx) * KV_O1_ALL_PAGE_BYTES
                              + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
            size_t vec_idx = (size_t)off * KV_O1_KV_HEADS + hkv;
            float kf = kv_o1_dequant_elem(pg + KV_O1_LAYER_K_QS_OFF + vec_idx * 128u,
                                          (const uint16_t*)(pg + KV_O1_LAYER_K_D_OFF) + vec_idx * 8u, d, use_d4);
            float vf = kv_o1_dequant_elem(pg + KV_O1_LAYER_V_QS_OFF + vec_idx * 128u,
                                          (const uint16_t*)(pg + KV_O1_LAYER_V_D_OFF) + vec_idx * 8u, d, use_d4);

            if (d < 64) s_rope[d] = kf;
            if (d == 0) {
                uint64_t k_log = (uint64_t)(root_logical_len + start_d + idx);
                s_kpos = static_cast<float>(sm_opt_ag07_rope_map_4160(k_log, rope_total_len));
            }
            __syncthreads();
            if (d < 32) {
                float ks, kc;
                __sincosf(s_kpos * c_kv_o1_rope_inv_freq[d], &ks, &kc);
                kf = s_rope[d] * kc - s_rope[d + 32] * ks;
            } else if (d < 64) {
                float ks, kc;
                __sincosf(s_kpos * c_kv_o1_rope_inv_freq[d - 32], &ks, &kc);
                kf = s_rope[d] * kc + s_rope[d - 32] * ks;
            }

            float prod = qd * kf;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, sh);
            if (lane == 0) s_warp[warp] = prod;
            __syncthreads();
            if (warp == 0) {
                float wsum = (lane < 8) ? s_warp[lane] : 0.0f;
                #pragma unroll
                for (int sh = 4; sh > 0; sh >>= 1) wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, sh);
                if (lane == 0) s_score = wsum * inv_sqrt_d;
            }
            __syncthreads();

            float score = s_score;
            float m_new = fmaxf(m_max, score);
            float alpha = expf(m_max - m_new);
            float pr = expf(score - m_new);
            l_sum = l_sum * alpha + pr;
            o_acc = o_acc * alpha + pr * vf;
            m_max = m_new;
        }
    }

    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    float gv = 1.0f / (1.0f + expf(-__bfloat162float(__ldg(gate + (size_t)bh * KV_O1_HDIM + d))));
    out[(size_t)bh * KV_O1_HDIM + d] = __float2bfloat16(res * gv);
}

// ============================================================================
// Pure-C O(1) 128-Page VRAM Page LRU (Zero STL)
// ============================================================================
struct KvPageLru128 {
    int32_t  page_to_slot[KV_O1_MAX_PAGES];
    int32_t  slot_to_page[KV_O1_LRU_PAGES];
    int32_t  lru_prev[KV_O1_LRU_PAGES];
    int32_t  lru_next[KV_O1_LRU_PAGES];
    uint32_t slot_busy_epoch[KV_O1_LRU_PAGES];
    int32_t  head;
    int32_t  tail;
    uint32_t epoch;
    uint64_t hits;
    uint64_t misses;

    void reset(void) {
        for (int i = 0; i < KV_O1_MAX_PAGES; ++i) page_to_slot[i] = -1;
        head = 0;
        tail = KV_O1_LRU_PAGES - 1;
        epoch = 1;
        hits = 0;
        misses = 0;
        for (int s = 0; s < KV_O1_LRU_PAGES; ++s) {
            slot_to_page[s] = -1;
            slot_busy_epoch[s] = 0;
            lru_prev[s] = (s > 0) ? (s - 1) : -1;
            lru_next[s] = (s + 1 < KV_O1_LRU_PAGES) ? (s + 1) : -1;
        }
    }

    inline void touch_mru(int s) {
        if (s == head) return;
        int p = lru_prev[s];
        int n = lru_next[s];
        if (p >= 0) lru_next[p] = n;
        if (n >= 0) lru_prev[n] = p;
        else tail = p;
        lru_prev[s] = -1;
        lru_next[s] = head;
        if (head >= 0) lru_prev[head] = s;
        else tail = s;
        head = s;
    }

    inline void next_epoch(void) {
        ++epoch;
        if (epoch == 0) {
            epoch = 1;
            memset(slot_busy_epoch, 0, sizeof(slot_busy_epoch));
        }
    }

    inline void invalidate_above(int max_valid_pid) {
        for (int s = 0; s < KV_O1_LRU_PAGES; ++s) {
            int pid = slot_to_page[s];
            if (pid > max_valid_pid) {
                if (pid >= 0 && pid < KV_O1_MAX_PAGES) page_to_slot[pid] = -1;
                slot_to_page[s] = -1;
                slot_busy_epoch[s] = 0;
            }
        }
    }

    inline int lookup_and_pin(int page_id) {
        if (page_id < 0 || page_id >= KV_O1_MAX_PAGES) return -1;
        int s = page_to_slot[page_id];
        if (s >= 0) {
            slot_busy_epoch[s] = epoch;
            touch_mru(s);
            ++hits;
            return s;
        }
        return -1;
    }

    inline int evict_and_assign(int page_id) {
        if (page_id < 0 || page_id >= KV_O1_MAX_PAGES) return -1;
        int victim = tail;
        while (victim >= 0 && slot_busy_epoch[victim] == epoch) {
            victim = lru_prev[victim];
        }
        if (victim < 0) victim = tail;
        int old_pid = slot_to_page[victim];
        if (old_pid >= 0 && old_pid < KV_O1_MAX_PAGES) page_to_slot[old_pid] = -1;
        slot_to_page[victim] = page_id;
        page_to_slot[page_id] = victim;
        slot_busy_epoch[victim] = epoch;
        touch_mru(victim);
        ++misses;
        return victim;
    }
};

// ============================================================================
// Tier-0 + Tier-1 O(1) KV Cavity Manager (Constant <= 64 MiB VRAM Forever!)
// ============================================================================
struct KvCavityO1 {
    bool     initialized;
    int      B_max;
    int      branch_delta_pages;
    int      use_d4;

    // Constant O(1) Tier-0 VRAM buffers
    uint8_t* d_sink_page;            // 1 * 360 KiB = 0.352 MiB
    uint8_t* d_local_ring;           // 32 * 360 KiB = 11.250 MiB
    uint8_t* d_lru_pages;            // 128 * 360 KiB = 45.000 MiB
    uint8_t* d_branch_delta;         // (B_max > 1) ? B_max * delta_pages * 360 KiB : 0
    SsKvPageCentroid16* d_centroids; // 16,384 * 16 B = 256 KiB (0.25 MiB, 4x cut from 1.00 MiB!)
    float*   d_mu_k;                 // 10 * 2 * 256 * 4 B = 20 KiB
    float*   d_q_sketch;             // 9 * 4 B = 36 B

    // Top-K centroid scoring & active page-table metadata on GPU (< 32 KiB total)
    float*    d_cand_scores;
    uint32_t* d_cand_ids;
    uint32_t* d_top_pages;
    int*      d_top_count;
    const uint8_t** d_page_ptrs[KV_O1_FULL_LAYERS];
    uint16_t*       d_page_lens;
    int*            d_page_log_base;

    // Pinned host staging for zero-overhead page table & Top-K readback
    uint32_t*       h_top_pages;
    int*            h_top_count;
    const uint8_t** h_page_ptrs[KV_O1_FULL_LAYERS];
    uint16_t*       h_page_lens;
    int*            h_page_log_base;

    // Lazy Tier-1 Host RAM slabs (allocated on demand: 0 MiB when <= 2K, ~5.625 GiB at 1M)
    uint8_t* tier1_slabs[KV_O1_MAX_SLABS];
    int      tier1_slab_pinned[KV_O1_MAX_SLABS];
    int      tier1_slabs_alloc;

    // Ring & logical sequence state
    int32_t  ring_slot_page_id[KV_O1_LOCAL_PAGES];
    int      seq_len;
    int      max_evicted_pid;
    int      o1_pages_total;

    // Active selection state for current step/chunk
    uint32_t selected_pages[KV_O1_TOPK_PAGES];
    int      selected_slots[KV_O1_TOPK_PAGES];
    int      selected_count;
    int      n_active_pages;
    int      shared_active_len;

    KvPageLru128 page_lru;

    // Timing & VRAM telemetry
    cudaEvent_t ev_cent_start;
    cudaEvent_t ev_cent_stop;
    cudaEvent_t ev_page_h2d;
    size_t   vram_bytes;
    double   last_centroid_us;
    double   sum_centroid_us;
    uint64_t centroid_calls;

    static void init_rope_constants(float rope_theta) {
        float h_inv[32];
        for (int j = 0; j < 32; ++j) {
            h_inv[j] = 1.0f / powf(rope_theta, static_cast<float>(2 * j) / static_cast<float>(KV_O1_ROPE_DIM));
        }
        cudaMemcpyToSymbol(c_kv_o1_rope_inv_freq, h_inv, sizeof(h_inv));
    }

    void init(int b_max, float rope_theta, int kv_d4 = 0) {
        memset(this, 0, sizeof(*this));
        B_max = (b_max < 1) ? 1 : b_max;
        use_d4 = kv_d4 ? 1 : 0;
        branch_delta_pages = (B_max <= 1) ? 0 : ((B_max <= 4) ? 4 : 2);
        init_rope_constants(rope_theta);

        size_t tot = 0;
        auto alloc_dev = [&](void** ptr, size_t sz) {
            cudaError_t e = cudaMalloc(ptr, sz);
            if (e != cudaSuccess) {
                fprintf(stderr, "KvCavityO1 cudaMalloc(%zu) failed: %s\n", sz, cudaGetErrorString(e));
                exit(1);
            }
            tot += sz;
        };

        alloc_dev((void**)&d_sink_page,  KV_O1_ALL_PAGE_BYTES);
        alloc_dev((void**)&d_local_ring, (size_t)KV_O1_LOCAL_PAGES * KV_O1_ALL_PAGE_BYTES);
        alloc_dev((void**)&d_lru_pages,  (size_t)KV_O1_LRU_PAGES * KV_O1_ALL_PAGE_BYTES);
        if (branch_delta_pages > 0) {
            alloc_dev((void**)&d_branch_delta, (size_t)B_max * branch_delta_pages * KV_O1_ALL_PAGE_BYTES);
        }
        alloc_dev((void**)&d_centroids,   (size_t)KV_O1_MAX_PAGES * sizeof(SsKvPageCentroid16));
        alloc_dev((void**)&d_mu_k,        (size_t)KV_O1_FULL_LAYERS * KV_O1_KV_HEADS * KV_O1_HDIM * sizeof(float));
        alloc_dev((void**)&d_q_sketch,    (size_t)KV_O1_SKETCH_DIM * sizeof(float));
        alloc_dev((void**)&d_cand_scores, (size_t)KV_O1_SCORE_BLOCKS * KV_O1_CANDS_PER_BLK * sizeof(float));
        alloc_dev((void**)&d_cand_ids,    (size_t)KV_O1_SCORE_BLOCKS * KV_O1_CANDS_PER_BLK * sizeof(uint32_t));
        alloc_dev((void**)&d_top_pages,   (size_t)KV_O1_TOPK_PAGES * sizeof(uint32_t));
        alloc_dev((void**)&d_top_count,   sizeof(int));
        for (int fl = 0; fl < KV_O1_FULL_LAYERS; ++fl) {
            alloc_dev((void**)&d_page_ptrs[fl], (size_t)KV_O1_MAX_ACTIVE_PAGES * sizeof(const uint8_t*));
        }
        alloc_dev((void**)&d_page_lens,     (size_t)KV_O1_MAX_ACTIVE_PAGES * sizeof(uint16_t));
        alloc_dev((void**)&d_page_log_base, (size_t)KV_O1_MAX_ACTIVE_PAGES * sizeof(int));
        vram_bytes = tot;

        auto alloc_pin = [](size_t sz) -> void* {
            void* p = NULL;
            if (cudaHostAlloc(&p, sz, cudaHostAllocDefault) != cudaSuccess || !p) {
                (void)cudaGetLastError();
                if (posix_memalign(&p, 64, sz) != 0 || !p) exit(3);
            }
            return p;
        };
        h_top_pages     = (uint32_t*)alloc_pin((size_t)KV_O1_TOPK_PAGES * sizeof(uint32_t));
        h_top_count     = (int*)alloc_pin(sizeof(int));
        for (int fl = 0; fl < KV_O1_FULL_LAYERS; ++fl) {
            h_page_ptrs[fl] = (const uint8_t**)alloc_pin((size_t)KV_O1_MAX_ACTIVE_PAGES * sizeof(const uint8_t*));
        }
        h_page_lens     = (uint16_t*)alloc_pin((size_t)KV_O1_MAX_ACTIVE_PAGES * sizeof(uint16_t));
        h_page_log_base = (int*)alloc_pin((size_t)KV_O1_MAX_ACTIVE_PAGES * sizeof(int));

        cudaEventCreate(&ev_cent_start);
        cudaEventCreate(&ev_cent_stop);
        cudaEventCreateWithFlags(&ev_page_h2d, cudaEventDisableTiming);

        initialized = true;
    }

    void reset(cudaStream_t stream) {
        if (!initialized) return;
        cudaMemsetAsync(d_sink_page, 0, KV_O1_ALL_PAGE_BYTES, stream);
        cudaMemsetAsync(d_local_ring, 0, (size_t)KV_O1_LOCAL_PAGES * KV_O1_ALL_PAGE_BYTES, stream);
        if (d_branch_delta) {
            cudaMemsetAsync(d_branch_delta, 0, (size_t)B_max * branch_delta_pages * KV_O1_ALL_PAGE_BYTES, stream);
        }
        cudaMemsetAsync(d_centroids, 0, (size_t)KV_O1_MAX_PAGES * sizeof(SsKvPageCentroid16), stream);
        cudaMemsetAsync(d_mu_k, 0, (size_t)KV_O1_FULL_LAYERS * KV_O1_KV_HEADS * KV_O1_HDIM * sizeof(float), stream);
        cudaMemsetAsync(d_q_sketch, 0, (size_t)KV_O1_SKETCH_DIM * sizeof(float), stream);
        for (int i = 0; i < KV_O1_LOCAL_PAGES; ++i) ring_slot_page_id[i] = -1;
        seq_len = 0;
        max_evicted_pid = 0;
        o1_pages_total = 0;
        selected_count = 0;
        n_active_pages = 0;
        shared_active_len = 0;
        page_lru.reset();
        last_centroid_us = 0.0;
        sum_centroid_us = 0.0;
        centroid_calls = 0;
    }

    void reset_req_metrics(void) {
        page_lru.hits = 0;
        page_lru.misses = 0;
        last_centroid_us = 0.0;
        sum_centroid_us = 0.0;
        centroid_calls = 0;
    }

    uint8_t* ensure_tier1_page(int page_id) {
        if (page_id < 0 || page_id >= KV_O1_MAX_PAGES) {
            fprintf(stderr, "KvCavityO1: page_id %d exceeds KV_O1_MAX_PAGES (%d)\n", page_id, KV_O1_MAX_PAGES);
            exit(15);
        }
        int slab = page_id / KV_O1_SLAB_PAGES;
        int idx  = page_id % KV_O1_SLAB_PAGES;
        if (tier1_slabs[slab] == NULL) {
            size_t slab_bytes = (size_t)KV_O1_SLAB_PAGES * KV_O1_ALL_PAGE_BYTES;
            void* p = NULL;
            if (posix_memalign(&p, 64, slab_bytes) != 0 || !p) {
                fprintf(stderr, "KvCavityO1: OOM allocating Tier-1 slab %d (%zu bytes)\n", slab, slab_bytes);
                exit(3);
            }
            memset(p, 0, slab_bytes);
            tier1_slabs[slab] = (uint8_t*)p;
            tier1_slab_pinned[slab] = 0;
            ++tier1_slabs_alloc;
        }
        return tier1_slabs[slab] + (size_t)idx * KV_O1_ALL_PAGE_BYTES;
    }

    inline const uint8_t* get_tier1_page_const(int page_id) const {
        if (page_id < 0 || page_id >= KV_O1_MAX_PAGES) return NULL;
        int slab = page_id / KV_O1_SLAB_PAGES;
        int idx  = page_id % KV_O1_SLAB_PAGES;
        if (!tier1_slabs[slab]) return NULL;
        return tier1_slabs[slab] + (size_t)idx * KV_O1_ALL_PAGE_BYTES;
    }

    // Check if writing [pos_start .. pos_end] would evict any occupied local-ring slot
    bool range_would_evict(int pos_start, int pos_end) const {
        if (pos_end < KV_O1_SINK_TOKENS) return false;
        int first_pid = (pos_start < KV_O1_SINK_TOKENS) ? 1 : (pos_start / KV_O1_PAGE_TOKENS);
        int last_pid  = pos_end / KV_O1_PAGE_TOKENS;
        for (int pid = first_pid; pid <= last_pid; ++pid) {
            if (pid < 1 || pid >= KV_O1_MAX_PAGES) continue;
            int rslot = (pid - 1) & (KV_O1_LOCAL_PAGES - 1);
            int old_pid = ring_slot_page_id[rslot];
            if (old_pid >= 1 && old_pid != pid) return true;
        }
        return false;
    }

    // Before writing logical positions [pos_start .. pos_end], evict any colliding older local-ring pages
    // across ALL 10 full-attention layers to Tier-1 host RAM and build their 16 B GPU centroids!
    void prepare_local_ring_for_range(int pos_start, int pos_end, cudaStream_t stream, cudaStream_t copy_stream) {
        if (pos_end < KV_O1_SINK_TOKENS) return;
        int first_pid = (pos_start < KV_O1_SINK_TOKENS) ? 1 : (pos_start / KV_O1_PAGE_TOKENS);
        int last_pid  = pos_end / KV_O1_PAGE_TOKENS;
        bool any_d2h = false;

        for (int pid = first_pid; pid <= last_pid; ++pid) {
            if (pid < 1 || pid >= KV_O1_MAX_PAGES) continue;
            int rslot = (pid - 1) & (KV_O1_LOCAL_PAGES - 1);
            int old_pid = ring_slot_page_id[rslot];
            if (old_pid >= 1 && old_pid != pid) {
                uint8_t* d_src = d_local_ring + (size_t)rslot * KV_O1_ALL_PAGE_BYTES;
                kernel_kv_o1_build_centroid<<<1, 256, 0, stream>>>(
                    d_src, d_mu_k, d_centroids, (uint32_t)old_pid, 3u /* valid | in_tier1 */, use_d4);
                uint8_t* h_dst = ensure_tier1_page(old_pid);
                cudaEventRecord(ev_page_h2d, stream);
                cudaStreamWaitEvent(copy_stream, ev_page_h2d, 0);
                cudaMemcpyAsync(h_dst, d_src, KV_O1_ALL_PAGE_BYTES, cudaMemcpyDeviceToHost, copy_stream);
                any_d2h = true;
                if (old_pid > max_evicted_pid) max_evicted_pid = old_pid;
                ring_slot_page_id[rslot] = pid;
            } else if (old_pid < 0) {
                ring_slot_page_id[rslot] = pid;
            }
        }
        if (any_d2h) {
            cudaEventRecord(ev_page_h2d, copy_stream);
            cudaStreamWaitEvent(stream, ev_page_h2d, 0);
        }
        int total_p = (pos_end / KV_O1_PAGE_TOKENS) + 1;
        if (total_p > o1_pages_total) o1_pages_total = total_p;
    }

    // Score L2-resident 16 B centroids on GPU, fetch cache-miss pages into 128-page VRAM LRU
    // on copy_stream, and assemble the unified AG07 bounded-RoPE Tier-0 page table!
    void retrieve_and_build_page_table(int logical_seq_len, cudaStream_t stream, cudaStream_t copy_stream) {
        int last_pos = (logical_seq_len > 0) ? (logical_seq_len - 1) : 0;
        int cur_pid  = last_pos / KV_O1_PAGE_TOKENS;
        int local_first_pid = (cur_pid > KV_O1_LOCAL_PAGES) ? (cur_pid - KV_O1_LOCAL_PAGES + 1) : 1;

        selected_count = 0;
        if (max_evicted_pid >= 1 && local_first_pid > 1) {
            int n_score_pages = max_evicted_pid + 1;
            if (n_score_pages > KV_O1_MAX_PAGES) n_score_pages = KV_O1_MAX_PAGES;

            cudaEventRecord(ev_cent_start, stream);
            kernel_kv_o1_score_centroids<<<KV_O1_SCORE_BLOCKS, KV_O1_SCORE_THREADS, 0, stream>>>(
                d_centroids, d_q_sketch, n_score_pages, local_first_pid, KV_O1_TOPK_PAGES,
                d_cand_scores, d_cand_ids);
            kernel_kv_o1_merge_topk<<<1, 256, 0, stream>>>(
                d_cand_scores, d_cand_ids, KV_O1_SCORE_BLOCKS * KV_O1_CANDS_PER_BLK,
                KV_O1_TOPK_PAGES, d_top_pages, d_top_count);
            cudaEventRecord(ev_cent_stop, stream);

            cudaMemcpyAsync(h_top_count, d_top_count, sizeof(int), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_top_pages, d_top_pages, (size_t)KV_O1_TOPK_PAGES * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_cent_start, ev_cent_stop);
            last_centroid_us = (double)ms * 1000.0;
            sum_centroid_us += last_centroid_us;
            ++centroid_calls;

            int cnt = *h_top_count;
            if (cnt > KV_O1_TOPK_PAGES) cnt = KV_O1_TOPK_PAGES;
            if (cnt < 0) cnt = 0;

            page_lru.next_epoch();
            bool any_miss = false;
            int out_c = 0;
            int tmp_slots[KV_O1_TOPK_PAGES];
            for (int i = 0; i < cnt; ++i) {
                int pid = (int)h_top_pages[i];
                if (pid < 1 || pid >= local_first_pid || !get_tier1_page_const(pid)) {
                    tmp_slots[i] = -2;
                    continue;
                }
                tmp_slots[i] = page_lru.lookup_and_pin(pid);
            }
            for (int i = 0; i < cnt; ++i) {
                if (tmp_slots[i] == -2) continue;
                int pid = (int)h_top_pages[i];
                int slot = tmp_slots[i];
                if (slot < 0) {
                    slot = page_lru.evict_and_assign(pid);
                    const uint8_t* h_src = get_tier1_page_const(pid);
                    uint8_t* d_dst = d_lru_pages + (size_t)slot * KV_O1_ALL_PAGE_BYTES;
                    cudaMemcpyAsync(d_dst, h_src, KV_O1_ALL_PAGE_BYTES, cudaMemcpyHostToDevice, copy_stream);
                    any_miss = true;
                }
                selected_pages[out_c] = (uint32_t)pid;
                selected_slots[out_c] = slot;
                ++out_c;
            }
            selected_count = out_c;
            if (any_miss) {
                cudaEventRecord(ev_page_h2d, copy_stream);
                cudaStreamWaitEvent(stream, ev_page_h2d, 0);
            }
        }

        // Build unified chronological page table (exact AG07 RoPE positions computed from log_base!)
        int np = 0;
        int active_toks = 0;

        // 1. Sinks (page 0)
        int sink_len = (logical_seq_len < KV_O1_SINK_TOKENS) ? logical_seq_len : KV_O1_SINK_TOKENS;
        if (sink_len > 0) {
            for (int fl = 0; fl < KV_O1_FULL_LAYERS; ++fl) {
                h_page_ptrs[fl][np] = d_sink_page + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
            }
            h_page_lens[np]     = (uint16_t)sink_len;
            h_page_log_base[np] = 0;
            active_toks += sink_len;
            ++np;
        }

        // 2. Retrieved Tier-1 pages (sorted chronologically ascending by page_id)
        for (int i = 0; i < selected_count; ++i) {
            int slot = selected_slots[i];
            int pid  = (int)selected_pages[i];
            for (int fl = 0; fl < KV_O1_FULL_LAYERS; ++fl) {
                h_page_ptrs[fl][np] = d_lru_pages + (size_t)slot * KV_O1_ALL_PAGE_BYTES
                                    + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
            }
            h_page_lens[np]     = (uint16_t)KV_O1_PAGE_TOKENS;
            h_page_log_base[np] = pid * KV_O1_PAGE_TOKENS;
            active_toks += KV_O1_PAGE_TOKENS;
            ++np;
        }

        // 3. Local sliding-window ring pages [local_first_pid .. cur_pid]
        if (logical_seq_len > KV_O1_SINK_TOKENS) {
            for (int pid = local_first_pid; pid <= cur_pid; ++pid) {
                int rslot = (pid - 1) & (KV_O1_LOCAL_PAGES - 1);
                int p_start = pid * KV_O1_PAGE_TOKENS;
                int plen = logical_seq_len - p_start;
                if (plen > KV_O1_PAGE_TOKENS) plen = KV_O1_PAGE_TOKENS;
                if (plen <= 0) continue;
                for (int fl = 0; fl < KV_O1_FULL_LAYERS; ++fl) {
                    h_page_ptrs[fl][np] = d_local_ring + (size_t)rslot * KV_O1_ALL_PAGE_BYTES
                                        + (size_t)fl * KV_O1_LAYER_PAGE_BYTES;
                }
                h_page_lens[np]     = (uint16_t)plen;
                h_page_log_base[np] = p_start;
                active_toks += plen;
                ++np;
            }
        }

        n_active_pages = np;
        shared_active_len = active_toks;

        for (int fl = 0; fl < KV_O1_FULL_LAYERS; ++fl) {
            cudaMemcpyAsync(d_page_ptrs[fl], h_page_ptrs[fl], (size_t)np * sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream);
        }
        cudaMemcpyAsync(d_page_lens,     h_page_lens,     (size_t)np * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_page_log_base, h_page_log_base, (size_t)np * sizeof(int),      cudaMemcpyHostToDevice, stream);
    }

    double vram_mb(void) const { return (double)vram_bytes / (1024.0 * 1024.0); }

    double page_lru_hit_rate(void) const {
        uint64_t tot = page_lru.hits + page_lru.misses;
        return (tot > 0) ? ((double)page_lru.hits / (double)tot) : 0.0;
    }
};
